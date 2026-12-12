# KnowledgeMesh — Hybrid Knowledge Graph + RAG Technical Intelligence System

**Version:** `1.1.0`  
**Core Stack:** FastAPI · Python 3.13 · Neo4j 5.26 + APOC / NetworkX · FAISS (`IndexFlatIP`) · BM25Okapi · FastEmbed ONNX (`BAAI/bge-small-en-v1.5`, 384d) · OpenRouter LLMs · React 19 + TypeScript + Tailwind CSS v4 + D3-Force Canvas

---

## 1. What KnowledgeMesh Is

**KnowledgeMesh** is a full-stack **Hybrid GraphRAG (Knowledge Graph + Retrieval-Augmented Generation)** technical intelligence platform. It ingests unstructured and semi-structured technical documents (research papers, PDFs, Word specs, Markdown, HTML, JSON, CSV, and web URLs), constructs both a **dual semantic/lexical index** and a **multi-relational Knowledge Graph**, and lets users query, stream, visualize, and benchmark retrieval strategies side by side.

### Core Problems It Solves
1. **Context fragmentation in pure vector RAG:** Splitting documents into chunks breaks cross-section and cross-document structural dependencies. KnowledgeMesh pairs retrieved `[Chunk N]` prose passages with `1–3` hop graph neighborhoods and shortest bridge paths.
2. **Lack of prose nuance & hub noise in pure KG QA:** Triples alone lose equations, exact metrics, and prose explanations, while naive graph traversals fan out into unrelated concepts. KnowledgeMesh enforces strict focus-token seeding, same-document affinity, and relevance-scored pruning.
3. **Wasteful & ungrounded LLM calls:** Greetings, out-of-corpus queries, and empty retrievals are intercepted deterministically before calling an LLM, preventing hallucinated citations and wasted API quota.
4. **Document metadata blindness & superscript corruption:** PDFs and IEEE-style papers often have superscripts attached to author names (`Sai Parab⁴`), empty PDF title metadata, and reference tables that outscore the paper's actual title in top-$K$ vector search. KnowledgeMesh extracts structured document metadata, normalizes superscripts cleanly, creates deterministic author/paper/institution graph triples, and routes metadata queries directly.

---

## 2. High-Level System Architecture

```mermaid
flowchart TB
    UI["React 19 + TypeScript Studio\n(D3-Force Canvas, SSE Copilot, 3-Way Compare)"]
    API["FastAPI + Uvicorn (Port 8000)\nREST + SSE (/api/* + SPA static dist)"]

    subgraph Ingestion["Ingestion & Extraction Pipeline"]
        PARSE["Multi-Format Parser\n(PyMuPDF, python-docx + OOXML XML, BS4)"]
        META["Header Metadata Extractor\n(Title, Authors, Affiliations, Abstract)"]
        NORM["normalize_text() + Semantic Chunker\n(650 chars, 100 overlap, Document Header)"]
        KG_DET["Deterministic Metadata KG\n(Person, Paper, Organization)"]
        KG_LLM["Bounded Parallel LLM KG Extractor\n(Probe + Semaphore(2), JSON Repair)"]
    end

    subgraph Storage["Hybrid Retrieval & Persistence"]
        EMB["FastEmbed ONNX\nBAAI/bge-small-en-v1.5 (384d)"]
        FAISS["Dual FAISS IndexFlatIP\n(chunks.faiss + entities.faiss)"]
        BM25["BM25Okapi + Cached Vocab Stats"]
        NEO["Neo4j 5.26 + APOC\n(Batched UNWIND Cypher)"]
        MIRROR["NetworkX MultiDiGraph Mirror\n(graph_mirror.json + PageRank + Communities)"]
    end

    subgraph Query["Query & Synthesis Engine"]
        ROUTER["Intent Router\n(7 intents + Focus Token Extractor)"]
        GATE["4-Gate Corpus Grounding Check\n(Zero-LLM Short-Circuit)"]
        RRF["Hybrid RRF (k=60) + Score Filter\n+ Focus-Token Graph Expansion"]
        LLM["OpenRouterClient\n(Cooldown Circuit Breaker + Stream/JSON)"]
    end

    UI <-->|"HTTP JSON / SSE"| API
    API --> PARSE --> META --> NORM
    NORM --> EMB --> FAISS
    NORM --> BM25
    META --> KG_DET
    NORM --> KG_LLM
    KG_DET --> NEO
    KG_DET --> MIRROR
    KG_LLM --> NEO
    KG_LLM --> MIRROR
    KG_DET --> EMB
    KG_LLM --> EMB

    API --> ROUTER --> GATE
    GATE -->|"insufficient_evidence"| API
    GATE -->|"grounded / metadata"| RRF
    RRF <--> FAISS
    RRF <--> BM25
    RRF <--> NEO
    RRF <--> MIRROR
    RRF --> LLM --> API
```

---

## 3. Repository & Directory Layout

| Path | Role |
|---|---|
| `backend/app/main.py` | FastAPI entrypoint, lifespan (Neo4j connect + embedding warmup), all 19 `/api/*` endpoints, and SPA static serving from `frontend/dist`. |
| `backend/app/config.py` | Pydantic `Settings` class, hot-reload of `.env` mtime changes, and safe non-secret persistence to `data/runtime_config.json`. |
| `backend/app/models.py` | Pydantic schemas (`EntityItem`, `RelationItem`, `GraphSnapshot`, `ChunkRecord`, `QueryRequest`, `ConfigUpdateRequest`, etc.). |
| `backend/app/services/embeddings.py` | Local ONNX `FastEmbed` (`BAAI/bge-small-en-v1.5`, 384d, L2-normalized) + optional OpenRouter embeddings provider. |
| `backend/app/services/metadata_extractor.py` | PDF page-1 largest-font title & wrapped-author extraction (`extract_pdf_metadata`) + header author/affiliation/abstract parser (`parse_header_metadata`). |
| `backend/app/services/docx_extractor.py` | Fault-tolerant DOCX parser (`python-docx` reading order + Strict OOXML XML recovery) + `extract_docx_metadata`. |
| `backend/app/services/ingestor.py` | File/URL/text ingestion orchestrator, semantic chunker, chunk header injection, parallel LLM KG extraction, deterministic metadata triples, and chunk-entity linkage. |
| `backend/app/services/vector_store.py` | Dual FAISS `IndexFlatIP` (`chunks.faiss`, `entities.faiss`), `BM25Okapi`, `RRF` fusion, and cached corpus token/document-frequency stats. |
| `backend/app/services/graph_store.py` | Async Neo4j Bolt driver (batched `UNWIND` Cypher writes, `1–3` hop traversal, `run_cypher` read-only sandbox) + persistent NetworkX mirror + PageRank & community detection. |
| `backend/app/services/query_router.py` | `normalize_text()`, conservative stemmer, stopword/framing-token filtering, 7-way intent classifier, and simple-factual query detection. |
| `backend/app/services/rag_engine.py` | Retrieval orchestration (`vector`, `graph`, `hybrid`), 4-gate grounding validator, metadata lookup, focus-token graph seeding, adaptive prompting, 3-way compare, and SSE streaming. |
| `backend/app/services/llm_client.py` | OpenRouter client with configurable 429/404 cooldown circuit breaker, zero-sleep model switching, truncated/wrapped KG JSON recovery, 60s key status caching, and completion telemetry logging. |
| `backend/app/services/demo_corpus.py` | Prebuilt enterprise demo datasets with curated seed graphs for instant zero-API-burn exploration. |
| `backend/tests/` | Unit & integration test suites (`test_routing_and_relevance.py`, `test_docx_ingestion.py`). |
| `frontend/src/` | React 19 + TypeScript SPA (`api.ts`, `App.tsx`, `types.ts`, and 10 UI components). |
| `docker-compose.yml` | Local `neo4j:5.26-community` + `apoc` container definition on ports `7474` (HTTP) and `7687` (Bolt). |
| `start.ps1` | Windows launcher starting FastAPI/Uvicorn on `http://127.0.0.1:8000` (which also serves the built frontend). |

### Persistent Runtime Storage (`DATA_DIR=./data`, gitignored)
- `data/vector_store/chunks.faiss` — 384d FAISS `IndexFlatIP` of document chunks
- `data/vector_store/entities.faiss` — 384d FAISS `IndexFlatIP` of canonical entity descriptions
- `data/vector_store/metadata.json` — Serialized `ChunkRecord`s, `entity_ids`, `entity_texts`, and document metadata (`extracted_title`, `authors`, `affiliations`, `filename`, `graph_status`, etc.)
- `data/graph_store/graph_mirror.json` — Synchronized NetworkX node/edge mirror
- `data/model_cache/` — Cached FastEmbed ONNX model weights (`BAAI/bge-small-en-v1.5`)
- `data/runtime_config.json` — Non-secret UI runtime overrides (`openrouter_model`, `embedding_provider`, `neo4j_uri`, `neo4j_user`)

---

## 4. How Data Ingestion Works

All file uploads (`/api/ingest/file`), URL imports (`/api/ingest/url`), raw text (`/api/ingest/text`), and demo presets (`/api/demo/load/{preset_id}`) flow through a fault-isolated 5-stage pipeline in `backend/app/services/ingestor.py`:

### Stage 1: Format Parsing & Structured Metadata Extraction
- **PDF (`pymupdf`):** Extracts page text and runs `extract_pdf_metadata()` on page 1 (`page.get_text("dict")`). Even when PDF metadata `title` is blank, it locates the largest-font spans near the top of page 1, joins wrapped title lines, and captures lines between the title and `Abstract` as author/affiliation candidates (joining wrapped author lines across line breaks).
- **DOCX (`docx_extractor.py`):** Validates ZIP/OOXML magic bytes (rejecting OLE2 encrypted `.doc`, `.xlsx`/`.pptx` renames, and corrupted archives). Primary extraction reads body paragraphs, tables, SDTs, and deduplicated headers/footers in reading order via `python-docx`; Strict OOXML (`purl.oclc.org`) or broken relationship packages fall back to direct XML parsing (`_extract_via_ooxml_xml`). `extract_docx_metadata()` checks `core_properties.title`, then `Title`/`Heading 1` style, then the first line, followed by `parse_header_metadata()`.
- **HTML / Web URLs (`BeautifulSoup`):** Strips `<script>`, `<style>`, `<noscript>`, navigation, headers, and footers.
- **Markdown / TXT / JSON / CSV:** UTF-8 BOM-safe decoding (`utf-8-sig`).

### Stage 2: Superscript-Safe Normalization & Semantic Chunking
- **`normalize_text()`** (`query_router.py`) replaces Unicode superscripts and footnote markers (`⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻*†‡`) with a space **before** `unicodedata.normalize("NFKC", ...)` so `"Parab⁴"` becomes `"Parab "` (never `"Parab4"`) and `"¹²³⁴⁵⁶⁷Department"` becomes `" Department"`.
- **`semantic_chunk_text()`** splits on paragraph boundaries (`\n\n`) and falls back to sentence splitting (`(?<=[.!?])\s+`) when a paragraph exceeds `chunk_size` (default `650` chars, `100` char overlap).
- Every `ChunkRecord` is prefixed with:
  ```text
  [Document: <extracted_title or title> | File: <filename>]
  <chunk body>
  ```
  This anchors every chunk to its true paper title and filename both in vector/BM25 indexes and in LLM prompts.

### Stage 3: Vector & Lexical Indexing (Fault-Isolated Commit)
- Chunks are embedded in batches of `32` via `BAAI/bge-small-en-v1.5` (384d L2-normalized float32 vectors) and committed to `chunks.faiss` + `BM25Okapi` **before** graph extraction runs, so an upstream LLM error never loses indexed vectors.
- Re-ingesting the same `doc_id` (`sha1(title:len:prefix)[:12]`) atomically replaces prior chunks and rebuilds BM25 + FAISS.

### Stage 4: Hybrid Knowledge Graph Extraction (Deterministic + Parallel LLM)
1. **Deterministic Metadata Triples (Zero LLM Calls):** Whenever authors are extracted from a paper/document header, `ingest_document()` automatically emits:
   - `Paper` node (`extracted_title`)
   - `Person` node for each author + `(Person)-[:AUTHORED]->(Paper)`
   - `Organization` node for each affiliation + `(Person)-[:AFFILIATED_WITH]->(Organization)`
2. **LLM Entity & Relation Extraction:**
   - Chunks are grouped into `~6,000`-char batches (capped at `6` batches per document to protect free-tier daily quota).
   - **Probe-then-fan-out:** Batch 0 runs first sequentially so any `429`/`404` model cooldowns or daily-quota/auth aborts take effect immediately; batches `1..5` then execute concurrently under `asyncio.Semaphore(2)`.
   - `extract_knowledge_graph()` requests at most 15 canonical entities and 20 `UPPER_SNAKE_CASE` relations (`max_tokens=3000`, `json_mode=True`, reasoning disabled).
   - **Resilient Parsing:** `_extract_json_block()` + `_repair_truncated_json()` + `_normalize_kg_payload()` handle Markdown fences, trailing commas, mid-stream truncated arrays (recovering complete elements before cutoff), wrapper keys (`knowledge_graph`, `graph`, `data`, `result`), and key aliases (`nodes`/`edges`, `from`/`to`, `predicate`).
   - If a batch fails LLM extraction, `_heuristic_fallback_triples()` extracts capitalized-phrase co-occurrences for that batch only (`graph_status="partial"` or `"fallback"`).

### Stage 5: Entity Resolution, Batched Neo4j Writes & Chunk Linkage
- **Entity Resolution (`_resolve_entity_id`):** Normalizes names via `normalize_text()`, maps to snake-case IDs, checks exact name/alias matches, and merges near-duplicates with `rapidfuzz.fuzz.token_sort_ratio >= 90`.
- **Dual Persistence:**
  - Local NetworkX `MultiDiGraph` saved to `data/graph_store/graph_mirror.json`.
  - If Neo4j Bolt is reachable, `_write_neo4j()` runs `UNWIND $entities AS ent MERGE (e:Entity {id: ent.id})` and **groups edges by relationship label** into batched `UNWIND $rows AS row` queries using two separate `MATCH` clauses (`MATCH (s:Entity ...)` + `MATCH (t:Entity ...)`)—eliminating both N+1 round-trips and Neo4j `CartesianProduct` warnings.
- Canonical entity descriptions are embedded into `entities.faiss`, and each chunk records the canonical `entity_ids` appearing in its normalized body text.

---

## 5. How Retrieval, Gating & Synthesis Work

### 5.1 Deterministic Intent Classification (`query_router.py`)
Every query is classified before touching embeddings or LLMs:

| Intent | Trigger Examples | Retrieval / Handling Behavior |
|---|---|---|
| `greeting` | `"hi"`, `"hello how are you"`, `"thanks"` | `skip_retrieval=True` (`0 ms`, zero embeddings, zero LLM calls). |
| `out_of_context` | Everyday off-topic keywords (`recipe`, `weather`, `cricket`, `movie`, etc.) | Runs corpus check with strict grounding gates; short-circuits if unindexed. |
| `metadata_question` | `title`, `author(s)`, `written by`, `who wrote`, `abstract`, `keywords`, `affiliation`, `published` | Bypasses top-$K$ drift & OOV gate; returns stored document metadata + chunks `0–1` + `1`-hop `Paper`/`Person` KG subgraph. |
| `relationship_question` | `connect`, `relationship`, `depend`, `path`, `impact`, `compare`, `vs` | Full multi-hop (`1–3`) subgraph + shortest bridge paths + RRF chunks. |
| `document_question` | `summarize`, `document`, `paper`, `pdf`, `mentioned`, `according to` | Applies document-title/filename affinity filtering (`_matched_doc_ids`). |
| `entity_question` | `"who is X"`, `"what is X"`, `"define X"`, `"describe X"` | Strict focus-token graph seeding (`hops=1`) + focus-token BM25 chunk rescue. |
| `technical_question` | Default technical / architecture / stack queries | Full hybrid RRF + multi-hop graph traversal + optional tech-stack categorization. |

### 5.2 Hybrid Vector + Lexical Search & Filtering (`vector_store.py`, `rag_engine.py`)
1. **Query Embedding:** Prepends BGE retrieval instruction (`"Represent this sentence for searching relevant passages: {query}"`).
2. **Parallel Search:** Runs FAISS dense cosine (`top_k * 2`) and normalized `BM25Okapi` (`top_k * 2`), fusing ranks via **Reciprocal Rank Fusion**:

   $$\text{RRF}(d) = \sum \frac{1}{60 + \text{rank}(d)}$$

3. **Exact Cosine Reconstruction:** If a chunk hit via BM25 wasn't in the dense top-$K$, its vector is reconstructed from `chunks.faiss` via `reconstruct(pos)` to compute exact cosine similarity (`dense_score`) and reject accidental keyword collisions.
4. **Threshold + Focus-Token Rescue (`_filter_chunks`):**
   - Standard pass: `dense_score >= 0.56` or (`bm25_score >= 2.0` and `dense_score >= 0.48`).
   - Exact focus-token rescue (when `route` is active): rescues exact proper-name / lexical matches (e.g., `"who is sai parab"` where `bm25=8.07`, `dense=0.3999`) when normalized chunk tokens cover the query's focus tokens (`dense >= 0.20` for full focus match, or `bm25 >= 4.0` and `dense >= 0.30`).

### 5.3 Four-Gate Evidence Grounding & Zero-LLM Short-Circuit
`_assess_query_grounding()` extracts `focus_tokens` (stripping stopwords and `GENERIC_QUERY_FRAMING_TOKENS`) and checks them against the cached corpus vocabulary + stems (`corpus_token_stats()` + graph entity names/aliases):
1. **Gate 1 (`no_corpus_vocabulary_match`):** 100% of focus tokens are OOV and `best_dense < 0.78` and `top_entity_score < 0.78`.
2. **Gate 2 (`ubiquitous_anchor_only_missing_target`):** Only ubiquitous corpus-wide terms (`df / n_chunks > 0.35`) matched while target terms are OOV (`oov_ratio >= 0.40`).
3. **Gate 3 (`majority_terms_missing_from_corpus`):** `>= 2` OOV terms (`oov_ratio >= 0.50`) without strong multi-term core match.
4. **Gate 4 (`multiple_missing_concepts_weak_evidence`):** `>= 2` OOV terms with weak dense/entity scores (`< 0.74`).

If `insufficient_evidence` is `True` **or** active mode retrieval returns empty (`0` chunks, `0` graph nodes, no metadata):
- `run_mode_once()`, `compare_all_modes()`, and `stream_graphrag_answer()` **do not call any LLM** (`llm_called: false`, `model: "grounding-gate"`, `llm_ms: 0.0`) and immediately return:
  > `"No relevant information was found in the indexed documents."`

### 5.4 Focus-Token Graph Seeding, Relevance Pruning & Cypher Sandbox
- **Strict Focus Seeding (`_select_graph_seeds`):** For `entity_question` and person/mention `document_question` queries, seeds are strictly restricted to entities whose `name`/`aliases` match the query's focus tokens—returning `0` graph nodes if none match rather than expanding from unrelated chunk concepts or hub nodes.
- **Traversal & Analytics (`graph_store.py`):** Uses Neo4j `MATCH (s:Entity)-[r*1..{hops}]-(t:Entity)` when live (or NetworkX BFS mirror), scoring neighbors by semantic score, query token overlap, same-document membership, and degree cap (`hops=1` for entity/metadata lookups), plus shortest bridge paths (`2 <= len <= 4`) and NetworkX PageRank + label-propagation communities.
- **Read-Only Cypher Explorer (`run_cypher`):** Rejects mutating keywords (`CREATE`, `MERGE`, `DELETE`, `DETACH`, `SET`, `REMOVE`, `DROP`, `CALL`, `LOAD CSV`, `FOREACH`) and unbounded `*` paths before execution, with a local-mirror `MATCH ... WHERE ... RETURN ... ORDER BY ... LIMIT` evaluator when Neo4j is offline.

### 5.5 Adaptive Prompt Templates (`_build_rag_prompt`)
- **Simple factual / metadata lookups (`is_simple_factual_query`):** Concise 1–3 sentence direct answer + `### Sources`.
- **Technology stack queries (`is_tech_stack_query`):** Strict categorized headings (`Programming Languages`, `Frontend Frameworks`, `Backend Technologies`, `Libraries`, `Development Tools`, `Styling and Design Systems`, `Sources`) with an explicit guard against misclassifying fonts/aesthetics as languages/frameworks.
- **Analytical / explanation queries:** Structured 5-section output (`Direct Answer`, `Explanation`, `Relevant Components`, `Relationships / Dependencies`, `Sources`).

---

## 6. LLM Orchestration & Resilience (`llm_client.py`)

- **Default Model Chain (`.env` / `config.py`):**
  1. Primary: `nvidia/nemotron-3.5-super-vl:free` (120B/12B MoE, 1M context)
  2. Fallback #1: `google/gemma-4-26b-a4b-it:free` (26B/4B MoE, 262K context)
  3. Fallback #2: `openrouter/free` (OpenRouter Auto Free Router)
- **Cooldown Circuit Breaker (`_available_models`, `_mark_failed`):**
  - `HTTP 429` (transient): cools down that model for `openrouter_rate_limit_cooldown_seconds` (default `600s`) or `Retry-After` if longer, and **immediately** advances to the next model with **zero sleep**.
  - `HTTP 429` (`free-models-per-day`): skips all remaining `:free` models for that request immediately.
  - `HTTP 404`: cools down the retired/missing model for `24h`.
  - `HTTP 401/402/403`: aborts immediately without retrying fallbacks (redacting any key substring from error messages).
  - Changing `OPENROUTER_API_KEY` in `.env` reloads automatically via mtime check and resets all cooldowns and caches.
- **Telemetry & Key Caching:**
  - Every `chat_complete()` and `stream_chat()` logs one summary line after body/stream completion:
    `LLM completed model=... purpose=... duration_ms=... prompt_tokens=... completion_tokens=... fallback_count=...`
  - `get_key_status()` caches `/api/v1/key` responses for `60s` to prevent redundant calls during UI status polling.

---

## 7. Complete Backend API Reference (`backend/app/main.py`)

| Method & Endpoint | Purpose |
|---|---|
| `GET /api/health` | Service liveness check. |
| `GET /api/status` | Neo4j status, vector/FAISS stats, embedding status, graph node/edge counts, LLM chain + cached OpenRouter key status, and config source metadata. |
| `GET /api/graph?limit=250` | Graph snapshot sorted by degree/PageRank with community IDs and backend indicator (`neo4j` or `local_mirror`). |
| `GET /api/graph/node/{node_id}` | Node attributes, degree, 1-hop neighborhood, and linked document chunks. |
| `GET /api/documents` | Lists indexed documents with chunk/entity/relation counts, extracted metadata, and status flags. |
| `POST /api/ingest/text` | Ingests raw text payload (`title`, `text`, `chunk_size`, `chunk_overlap`, `extract_with_llm`). |
| `POST /api/ingest/file` | Multipart upload for PDF, DOCX, MD, TXT, HTML, JSON, CSV (25 MB cap) with metadata extraction. |
| `POST /api/ingest/url` | Fetches, cleans HTML, and ingests a web page. |
| `GET /api/demo/presets` | Lists curated demo datasets. |
| `POST /api/demo/load/{preset_id}?use_llm=false` | Loads a demo preset using curated triples or live LLM extraction. |
| `DELETE /api/documents/{doc_id}` | Removes document chunks from FAISS/BM25, cleans Neo4j/mirror nodes & edges, and rebuilds entity FAISS. |
| `POST /api/reset` | Clears all FAISS indexes, BM25, documents, and graph stores. |
| `POST /api/query` | Single-mode RAG/KG/Hybrid query (`vector`, `graph`, or `hybrid`). |
| `POST /api/query/stream` | SSE stream emitting `step`, `context`, `model`, `token`, `done`, or `error` events. |
| `POST /api/compare` | Runs `vector`, `graph`, and `hybrid` side-by-side sharing 1 query embedding + search with independent LLM error isolation. |
| `POST /api/search/debug` | Returns raw `hybrid` (RRF), `dense`, `bm25`, and `entities` scores for retrieval debugging. |
| `POST /api/cypher` | Executes read-only Cypher queries against Neo4j (or local mirror fallback). |
| `POST /api/neo4j/sync` | Pushes the full local NetworkX mirror into Neo4j via batched `UNWIND` writes. |
| `POST /api/config` | Validates and updates active LLM model, embedding provider, and Neo4j credentials (persisting only non-secret fields to `runtime_config.json`). |
| `GET /{full_path:path}` | Serves the built React SPA (`frontend/dist/index.html`). |

---

## 8. Frontend Studio (`frontend/src/`)

Built with **React 19**, **TypeScript**, **Tailwind CSS v4**, **lucide-react**, **react-markdown + remark-gfm**, and **d3-force** (`frontend/vite.config.ts` proxies `/api` to `http://127.0.0.1:8000` in dev mode; production assets in `frontend/dist` are served directly by FastAPI):

| Tab (`Sidebar.tsx`) | Component | Capabilities |
|---|---|---|
| **Dashboard** | `Dashboard.tsx` | Workspace metrics (documents, chunks, graph nodes/edges, Neo4j/Mirror state, OpenRouter key health) + session activity feed. |
| **Explore & Copilot** | `ChatCopilot.tsx` | Live SSE streaming chat with step trace (`routing` → `embedding` → `retrieval` → `synthesis`), inline `[Chunk N]` citations, and active subgraph highlighting. |
| **Ingest Studio** | `IngestStudio.tsx` | Drag-and-drop file upload (180s timeout), URL & raw text ingestion, demo preset loader, document library management, and Neo4j sync trigger. |
| **Knowledge Graph** | `KnowledgeGraphCanvas.tsx` | Interactive HTML5 Canvas + `d3-force` graph explorer with node/edge inspection, community coloring, search/focus, and query subgraph overlays. |
| **Compare Retrieval** | `ArenaCompare.tsx` | 3-column side-by-side benchmark (`Pure Vector RAG` vs `Pure Knowledge Graph` vs `KnowledgeMesh Hybrid`) with per-mode latency, chunk/node counts, and isolated error panels. |
| **Query Lab** | `CypherVectorLab.tsx` | Interactive read-only Cypher console + Hybrid/Dense/BM25/Entity score debugger (`/api/search/debug`). |
| **LLM & Stack** | `ArchitectureLab.tsx` | Model profile matrix, context windows, structured-output support, and system architecture inspector. |
| **Settings** | `Settings.tsx` | Runtime configuration for OpenRouter model selection, embedding provider, and Neo4j Bolt/AuraDB configuration. |

---

## 9. Team Role & Work Division (4 Members — 25% Each)

| Member | Role | Core Scope & Owned Modules | Share |
|---|---|---|---|
| **Om** | **Simple RAG, Document Ingestion & Vector Search** | Multi-format file/URL parsing (`docx_extractor.py`, `metadata_extractor.py`), superscript normalization & semantic chunking (`ingestor.py`), 384d FastEmbed ONNX (`embeddings.py`), FAISS + BM25 + RRF search (`vector_store.py`), pure-RAG mode (`rag_engine.py`), and `test_docx_ingestion.py`. | **25%** |
| **Sanskar** | **Frontend Studio & Client Integration** | Full React 19 + TypeScript + Tailwind CSS v4 SPA (`App.tsx`, `api.ts`, `types.ts`), all 8 workspace views (`Dashboard`, `ChatCopilot`, `IngestStudio`, `KnowledgeGraphCanvas` D3-Force, `ArenaCompare`, `CypherVectorLab`, `ArchitectureLab`, `Settings`), SSE streaming UI, and Vite build. | **25%** |
| **Sai** | **Knowledge Graph Storage, Neo4j & Infrastructure** | Docker Neo4j 5.26 + APOC (`docker-compose.yml`), async Bolt driver, batched `UNWIND` Cypher writes, NetworkX local mirror & sync, fuzzy entity resolution, PageRank/community analytics, read-only Cypher sandbox (`graph_store.py`), plus `config.py`, `models.py`, `start.ps1`, and `LocalMirrorCypherTests` / `SettingsPersistenceAndValidationTests`. | **25%** |
| **Shourya** | **KG Extraction, GraphRAG Routing & LLM Orchestration** | OpenRouter client with 600s cooldown circuit breaker & completion telemetry (`llm_client.py`), LLM KG extraction & truncated-JSON repair + deterministic `Person`/`Paper`/`Organization` triples, 7-intent router (`query_router.py`), 4-gate grounding (zero-LLM short-circuit), focus-token graph seeding, 1–3 hop GraphRAG traversal, 3-way compare backend (`rag_engine.py`, `demo_corpus.py`), and `test_routing_and_relevance.py`. | **25%** |

---

## 10. Configuration, Setup & Running the Project

### 1. Environment Configuration
Copy `.env.example` to `.env` and add your `OPENROUTER_API_KEY`:
```powershell
Copy-Item .env.example .env
```
Key variables in `.env.example`:
- `OPENROUTER_API_KEY` — OpenRouter API secret (kept strictly in `.env` or session memory; never written to `runtime_config.json` or logs).
- `OPENROUTER_MODEL` — Default: `nvidia/nemotron-3.5-super-vl:free`.
- `OPENROUTER_FALLBACK_MODELS` — Default: `google/gemma-4-26b-a4b-it:free,openrouter/free`.
- `OPENROUTER_RATE_LIMIT_COOLDOWN_SECONDS` — Default: `600`.
- `NEO4J_URI`, `NEO4J_USER`, `NEO4J_PASSWORD`, `NEO4J_DATABASE` — Supports local Docker (`bolt://localhost:7687`) or Neo4j AuraDB (`neo4j+s://...` with `neo4j+ssc://` fallback).
- `EMBEDDING_PROVIDER` — `local` (`BAAI/bge-small-en-v1.5`, 384d, zero quota) or `openrouter`.
- `DATA_DIR` — Default: `./data`.

### 2. Optional: Start Neo4j 5.26 + APOC via Docker
```powershell
docker compose up -d
```
*(If Neo4j is not running, KnowledgeMesh runs seamlessly on its local NetworkX mirror and lets you sync to Neo4j anytime via the UI or `/api/neo4j/sync`.)*

### 3. Install & Build
```powershell
# Backend virtual environment
python -m venv .venv
.\.venv\Scripts\pip.exe install -r backend/requirements.txt

# Frontend build (served by FastAPI at http://127.0.0.1:8000)
cd frontend
npm install
npm run build
cd ..
```

### 4. Launch & Verify
- **Run full stack (http://127.0.0.1:8000):**
  ```powershell
  powershell -ExecutionPolicy Bypass -File .\start.ps1
  ```
- **Optional Vite hot-reload dev server (http://localhost:5173):**
  ```powershell
  cd frontend
  npm run dev
  ```
- **Run backend test suite:**
  ```powershell
  .\.venv\Scripts\python.exe -m unittest discover -s backend/tests -v
  ```
