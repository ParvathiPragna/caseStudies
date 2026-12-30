# Case Study: LangChain RAG AI Agent for Support Query Resolution

> **Context & Honesty Note:** This document captures the **architecture, design decisions, and engineering trade-offs** of an internal Confluence-sourced RAG support assistant built in a regulated financial-services environment (no proprietary data, internal schemas, or confidential metrics are included). All specific numbers reflect recalled configuration choices and approximate runtime behavior.

---

## 1. Executive Summary

Support engineers handling complex product and compliance-adjacent queries spent significant time manually searching sprawling Confluence spaces to verify rules, procedures, and edge cases before advising end users.

To reduce lookup time while keeping answers **grounded, auditable, and strictly inside the firm's network perimeter**, I built an internal **LangChain-based RAG (Retrieval-Augmented Generation) AI agent** backed by **Elasticsearch 8.x KNN (`dense_vector` + HNSW)**, a **cross-encoder reranker (`MiniLM-L6-v2`)**, an **internal LLM serving platform**, and a **RAGAS + SME golden-set evaluation pipeline**.

### Key Engineering Specs at a Glance

| Component | Design Choice | Why It Was Chosen |
| --- | --- | --- |
| **Orchestration** | LangChain | Modular pipeline for loaders, splitters, retrievers, prompt assembly, and LLM integration |
| **Knowledge Source** | Internal Confluence spaces | Authoritative internal documentation with existing space-level ACLs |
| **Chunking** | `RecursiveCharacterTextSplitter` — **512 tokens**, **50-token overlap** | Balances context completeness vs. retrieval precision across variable-length Confluence pages |
| **Chunk Metadata** | `page_title`, `space_key`, `last_modified`, `author` (sanitized before embedding) | Traceable citations, freshness checks, and source-level filtering |
| **Vector Store** | **Elasticsearch 8.x KNN** (`dense_vector`, HNSW: `m=16`, `ef_construction=100`) | Reused existing internal ES infrastructure; avoided onboarding an external vendor (e.g., Pinecone) |
| **Two-Stage Retrieval** | Stage 1: ANN KNN **`top-20`** → Stage 2: **`MiniLM-L6-v2` cross-encoder** rerank to **`top-5`** | Cross-encoder catches fine-grained query–chunk relevance that bi-encoder ANN alone misses |
| **LLM Serving** | Internal LLM platform (inside network perimeter) | Kept internal data off external APIs (+~200 ms overhead accepted for security/compliance) |
| **Caching** | Query embedding cache (**1-hour TTL**) | Cuts redundant embedding computation on repeated/similar support questions |
| **Latency** | **~1.2s P95** end-to-end | Fast enough for interactive support-desk lookups |
| **Evaluation** | **RAGAS** (faithfulness, answer relevancy, context precision, context recall) + **~100 SME-curated golden Q&A pairs** | Measures retrieval and generation separately to isolate real bottlenecks |
| **Privacy & ACLs** | Service-account Confluence space permissions; stripped author names & `@`-mentions pre-embedding | Prevented unauthorized space indexing and avoided leaking org-chart details in answers |

---

## 2. Architecture Overview

```mermaid
flowchart LR
    subgraph Ingestion ["Offline / Scheduled Ingestion Pipeline"]
        C["Confluence Spaces\n(Service-Account ACLs)"] --> S["Sanitizer\nStrip author names &\n@-mentions from text"]
        S --> CH["LangChain\nRecursiveCharacterTextSplitter\n512 tokens / 50 overlap"]
        CH --> M["Attach Metadata\npage_title, space_key,\nlast_modified, author"]
        M --> E1["Embedding Model"]
        E1 --> ES[("Elasticsearch 8.x\ndense_vector (HNSW)\nm=16, ef_construction=100")]
    end

    subgraph Runtime ["Online Support Query Path (~1.2s P95)"]
        U["Support Engineer Query"] --> EC{"Embedding Cache\n(1-hr TTL)"}
        EC -- "Hit" --> KNN["ES KNN ANN Search\nTop-20 Candidates"]
        EC -- "Miss" --> E2["Embed Query"] --> KNN
        ES -.-> KNN
        KNN --> RR["Cross-Encoder Reranker\nMiniLM-L6-v2\nTop-20 -> Top-5"]
        RR --> P["Grounded Prompt Assembly\n(Top-5 Chunks + Citations)"]
        P --> LLM["Internal LLM Platform\n(+~200 ms, in-perimeter)"]
        LLM --> A["Grounded Answer +\nSource Page Links"]
    end

    subgraph Eval ["Evaluation & Quality Loop"]
        G["~100 SME-Curated\nGolden Q&A Pairs"] --> RG["RAGAS Scoring\nFaithfulness | Relevancy\nContext Precision | Recall"]
        Runtime -.-> RG
    end
```

---

## 3. Component Deep Dive & Design Rationale

### 3.1 Ingestion & Confluence-Specific Challenges
Confluence documentation is messy compared to clean benchmark PDFs:
- Page lengths vary wildly (from 2-line stubs to sprawling multi-section runbooks).
- Pages embed internal org signals (`@`-mentions, author attributions) that are irrelevant to technical support answers.
- Space permissions differ across teams — indexing blindly risks exposing restricted pages to unauthorized support users.

**Mitigations:**
1. **Source-level ACL enforcement:** The ingestion job authenticated via a scoped service account and indexed *only* Confluence spaces/pages that the service account had read access to.
2. **Pre-embedding sanitization:** Author names and `@`-mentions were stripped from the embedded text body so the LLM wouldn't echo org-chart details (who owns/wrote what, or personal handles) in user-facing answers.
3. **Structured metadata preserved separately:** `page_title`, `space_key`, `last_modified`, and `author` metadata were stored alongside chunks for citation rendering, freshness auditing, and operational filtering (without injecting author names into generated prose).

> **Note on PII:** Because the source corpus was internal product/technical documentation rather than customer records, heavy free-text PII scrubbing (regex/NER redaction pipelines) was not required — stripping `@`-mentions and author names addressed the primary internal leakage vector cleanly.

---

### 3.2 Chunking Strategy (512 Tokens / 50-Token Overlap)
Used LangChain's `RecursiveCharacterTextSplitter`:
- **Chunk size: `512` tokens** — large enough to preserve a complete policy paragraph, troubleshooting step, or table context, yet small enough to keep retrieval embeddings focused on one topic.
- **Overlap: `50` tokens (~10%)** — prevented rules, conditions, or sentences sitting on chunk edges from being severed from their heading or exception clause.
- **Why recursive instead of fixed-character splitting?** Recursive splitting prioritizes natural boundaries (paragraphs → newlines → sentences → words), reducing mid-sentence truncation on variable-length Confluence pages.

---

### 3.3 Vector Store: Elasticsearch 8.x KNN (HNSW)
Instead of introducing an external SaaS vector database like Pinecone, we used **Elasticsearch 8.x** with a `dense_vector` field backed by **HNSW (Hierarchical Navigable Small World)** graphs.

- **Why Elasticsearch over Pinecone?**
  - **Existing platform:** ES was already approved, operated, monitored, and secured inside GS's infrastructure.
  - **Zero new vendor risk:** No external procurement, security review, or data egress approval required.
  - **Operational simplicity:** Metadata filtering, document storage, and vector search lived in one battle-tested system.
- **HNSW Hyperparameters:**
  - **`m = 16`** — maximum number of bi-directional links per node in the graph. `16` is a well-established sweet spot balancing high recall against memory footprint and index build cost.
  - **`ef_construction = 100`** — size of the dynamic candidate list explored while building the graph. Higher values build a more accurate graph (better recall at query time) at the cost of slower indexing; `100` gave strong recall without slowing down scheduled Confluence re-indexing.

---

### 3.4 Two-Stage Retrieval: KNN Top-20 → Cross-Encoder Top-5
A **bi-encoder** (used for ES KNN) encodes the query and each chunk *independently*, making it super fast for approximate nearest-neighbor search — but it can't model rich token-by-token interactions between the query and candidate chunk.

To fix that, we inserted a **cross-encoder reranker (`MiniLM-L6-v2`)** between ANN retrieval and prompt assembly:
1. **Stage 1 (Recall-focused):** ES KNN retrieves the **`top-20`** candidate chunks.
2. **Stage 2 (Precision-focused):** `MiniLM-L6-v2` scores each `(query, chunk)` pair *jointly* and keeps only the **`top-5`** chunks for the LLM prompt.

**Why it mattered in practice:**
On multi-section Confluence pages (where several sections share similar product vocabulary), the semantically closest vector in KNN wasn't always the one directly answering the user's specific condition or edge case. Reranking sharply improved **answer coherence** and **context precision** while keeping the LLM context window concise (only 5 chunks instead of 20).

---

### 3.5 Security, Internal LLM Serving & Latency Budget (~1.2s P95)
Every step had to stay inside the firm's network perimeter:
- **Internal LLM platform:** Rather than calling an external LLM API directly, inference ran through an approved internal model-serving platform. This added **~200 ms** of network/gateway overhead, which was an intentional trade-off to keep internal Confluence content strictly in-perimeter.
- **Embedding cache (1-hour TTL):** Repeated or frequently asked support queries hit a cache with a 1-hour TTL, avoiding redundant embedding calls and smoothing peak latency.
- **Conceptual P95 latency breakdown (~1.2s total):**
  1. Query embedding (on cache miss)
  2. Elasticsearch KNN ANN search (`top-20`)
  3. Cross-encoder rerank (`MiniLM-L6-v2`, 20 pairs → `top-5`)
  4. Prompt assembly + internal LLM call (including ~200 ms platform overhead)

*(Exact per-stage ms splits weren't extracted before garden leave, so frame stage breakdowns as approximate/conceptual in interviews.)*

---

### 3.6 Evaluation Framework (RAGAS + SME Golden Set)
Rather than judging quality by "vibes," evaluation separated **retrieval quality** from **generation quality**:

1. **Automated metrics via RAGAS:**
   - **Faithfulness** — are generated claims actually supported by the retrieved `top-5` chunks? (Checks hallucination risk.)
   - **Answer Relevancy** — does the answer actually address the support engineer's question?
   - **Context Precision** — are the relevant chunks ranked near the top of the `top-5`?
   - **Context Recall** — did the `top-5` reranked chunks actually contain the ground-truth answer?
2. **Manual golden-set evaluation:**
   - **~100 curated Q&A pairs** derived directly from real Confluence pages and scored by **SMEs (Subject Matter Experts)**.
   - Used as the anchor to verify whether automated RAGAS scores agreed with real support-engineer judgment and to confirm `top-5` reranked chunks contained the required answer (`context_recall`).

---

## 4. What I Would Improve Next (Production Roadmap)

Great talking points for *"What would you do differently in v2?"*:

1. **Hybrid Retrieval (BM25 + KNN via RRF):** Elasticsearch 8.x natively supports both BM25 lexical search and KNN vector search. Combining them with Reciprocal Rank Fusion (RRF) handles exact error codes, config keys, and policy IDs even better than dense KNN alone.
2. **Document-Level / Header-Aware Chunking:** Preserving Confluence heading breadcrumbs (`Space > Page > H2 > H3`) inside each chunk keeps tables and short subsections grounded in context.
3. **Abstention & Confidence Guardrails:** Explicit "not found in documentation" fallback when reranker scores fall below a calibrated threshold (demonstrated in my local `rag-tuning-lab` portfolio project!).
4. **Incremental Confluence Sync + Deletion Propagation:** Moving from scheduled full/batch re-indexing to webhook-driven or delta sync using `last_modified` timestamps so stale or deleted pages are purged immediately.
5. **Continuous Production Log Analysis:** Logging query, retrieved chunk IDs, reranker scores, latency, and SME thumbs-up/down to systematically discover missing docs and retrieval drift.
