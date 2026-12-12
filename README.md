# KnowledgeMesh

**Hybrid Knowledge Graph + RAG Technical Intelligence System**

KnowledgeMesh is a full-stack **GraphRAG** platform that combines **Neo4j** multi-hop knowledge graphs with **FAISS + BM25** semantic/lexical retrieval and **OpenRouter LLM** synthesis. Upload technical docs, specs, policies, manuals, research papers, or web pages—then explore the generated knowledge graph interactively, stream cited answers, run read-only Cypher queries, and benchmark retrieval modes side by side.

---

## Key Features

- **Multi-Format Document Ingestion:** Parses `PDF`, `DOCX` (including Strict OOXML recovery), `MD`, `TXT`, `HTML`, `JSON`, `CSV`, and live web URLs with semantic paragraph/sentence chunking and automatic document metadata extraction (titles, authors, affiliations).
- **Dual Vector + Lexical Retrieval:** Combines **FAISS `IndexFlatIP`** (384d local ONNX `BAAI/bge-small-en-v1.5` embeddings) and **BM25Okapi** via **Reciprocal Rank Fusion (RRF, $k=60$)** with exact cosine similarity verification and Unicode marker/superscript normalization.
- **Automated Knowledge Graph Construction:** Extracts typed entities and directional relationships in bounded parallel batches using OpenRouter LLMs (with truncated-JSON recovery and heuristic fallback), plus deterministic document/author/organization metadata triples.
- **Neo4j + Local Mirror Persistence:** Writes batched `UNWIND` Cypher `MERGE` updates to **Neo4j 5.26 + APOC** (local Docker or AuraDB) while maintaining a synchronized **NetworkX** JSON mirror so the app works seamlessly even without Neo4j running.
- **Intent Routing & Evidence Grounding:** Classifies queries (`greeting`, `metadata_question`, `relationship_question`, `document_question`, `entity_question`, `technical_question`, `out_of_context`), validates corpus vocabulary coverage across 4 grounding gates, and short-circuits unanswerable queries with **zero LLM calls**.
- **3-Way Retrieval Compare Arena:** Benchmarks **Pure Vector RAG**, **Pure Knowledge Graph**, and **KnowledgeMesh Hybrid** side by side with shared query embeddings and per-mode error isolation.
- **Resilient LLM Client:** Supports configurable primary/fallback chains with per-model cooldowns (`600s` on `429`, `24h` on `404`), instant zero-sleep fallback switching, and per-call latency/token telemetry.

---

## Architecture Overview

```mermaid
flowchart LR
    UI["React 19 + TypeScript UI\n(D3-Force Graph, SSE Copilot, 3-Way Compare)"]
    API["FastAPI + Uvicorn (Port 8000)"]

    subgraph Ingestion["Ingestion Pipeline"]
        PARSE["Document & URL Parsers\n(PyMuPDF, python-docx, BS4)"]
        CHUNK["Metadata + Text Normalization\n& Semantic Chunking"]
        KG["Parallel LLM + Metadata\nKG Extraction"]
    end

    subgraph Storage["Vector & Graph Stores"]
        VEC["FAISS (384d BGE) + BM25Okapi"]
        GRAPH["Neo4j 5.26 + APOC\n(with NetworkX Mirror)"]
    end

    subgraph Query["Query & Synthesis"]
        ROUTE["Intent Router & 4-Gate Grounding"]
        HYB["RRF + Focus-Token Graph Expansion"]
        LLM["OpenRouter LLM Client"]
    end

    UI <-->|"REST / SSE"| API
    API --> PARSE --> CHUNK --> VEC
    CHUNK --> KG --> GRAPH
    KG --> VEC

    API --> ROUTE --> HYB
    HYB <--> VEC
    HYB <--> GRAPH
    HYB --> LLM --> API
```

---

## Tech Stack

| Layer | Technologies |
|---|---|
| **Backend** | Python 3.13, FastAPI, Uvicorn, Pydantic v2, `sse-starlette`, `httpx` |
| **Embeddings & Search** | FastEmbed ONNX (`BAAI/bge-small-en-v1.5`, 384d), `faiss-cpu` (`IndexFlatIP`), `rank-bm25` |
| **Knowledge Graph** | Neo4j 5.26 + APOC (`neo4j` async driver), NetworkX (`MultiDiGraph`), `rapidfuzz` |
| **Document Parsing** | PyMuPDF (`pymupdf`), `python-docx` + OOXML XML recovery, `beautifulsoup4` |
| **LLM Orchestration** | OpenRouter API (`nvidia/nemotron-3.5-super-vl:free` primary, `google/gemma-4-26b-a4b-it:free` & `openrouter/free` fallbacks) |
| **Frontend** | React 19, TypeScript, Tailwind CSS v4, Vite 6, `d3-force`, `lucide-react`, `react-markdown` |

---

## How It Works

### 1. Ingestion Pipeline
1. **Parse & Extract Metadata:** Extracts clean text along with document titles, authors, and organizations from headers/properties.
2. **Normalize & Chunk:** Normalizes footnote/superscript markers cleanly and splits text into ~650-character semantic chunks (100-character overlap) prefixed with `[Document: <title> | File: <filename>]`.
3. **Index Vectors First:** Generates 384d L2-normalized embeddings and saves to `chunks.faiss` + `BM25Okapi` before running graph extraction.
4. **Build Knowledge Graph:** Runs a fast first-batch probe followed by bounded parallel LLM calls (`asyncio.Semaphore(2)`) to extract entities and `UPPER_SNAKE_CASE` relations, merges fuzzy duplicates (`rapidfuzz >= 90`), and writes batched `UNWIND` Cypher queries to Neo4j + `graph_mirror.json`.

### 2. Query & Retrieval Pipeline
1. **Route Intent:** Greetings skip retrieval (`0 ms`); metadata queries (`title`, `author`, `abstract`, `affiliation`) retrieve stored document metadata and lead chunks directly; technical/entity/relationship queries run hybrid search.
2. **Hybrid Search & Grounding:** Fuses dense FAISS + BM25 via RRF, verifies cosine/lexical thresholds, and runs a 4-gate out-of-vocabulary check. Empty or ungrounded queries return `"No relevant information was found in the indexed documents."` without calling an LLM.
3. **Graph Traversal & Synthesis:** Seeds graph expansion strictly from focus-token-matched entities (`1–3` hops, `1`-hop for entity lookups), computes shortest bridge paths, and streams a grounded response with inline `[Chunk N]` citations.

---

## Project Structure

```text
├── backend/
│   ├── app/
│   │   ├── main.py                     # FastAPI routes & SPA serving
│   │   ├── config.py                   # .env & runtime_config.json settings
│   │   ├── models.py                   # Pydantic request/response schemas
│   │   └── services/
│   │       ├── embeddings.py           # Local FastEmbed (384d) & OpenRouter embeddings
│   │       ├── ingestor.py             # Ingestion pipeline & parallel KG extraction
│   │       ├── docx_extractor.py       # DOCX parser + Strict OOXML fallback
│   │       ├── metadata_extractor.py   # PDF/DOCX header metadata extraction
│   │       ├── vector_store.py         # Dual FAISS + BM25 + RRF engine
│   │       ├── graph_store.py          # Neo4j async driver + NetworkX mirror & Cypher
│   │       ├── query_router.py         # Text normalization & 7-intent query router
│   │       ├── rag_engine.py           # Grounding gates, GraphRAG, Compare & SSE
│   │       ├── llm_client.py           # OpenRouter client, cooldowns & JSON repair
│   │       └── demo_corpus.py          # Prebuilt demo datasets
│   ├── tests/                          # Unit & integration tests
│   └── requirements.txt
├── frontend/
│   ├── src/
│   │   ├── api.ts, App.tsx, types.ts   # Typed REST/SSE client & workspace shell
│   │   └── components/                 # Dashboard, ChatCopilot, IngestStudio,
│   │                                   # KnowledgeGraphCanvas, ArenaCompare,
│   │                                   # CypherVectorLab, ArchitectureLab, Settings
│   ├── package.json
│   └── vite.config.ts
├── docker-compose.yml                  # Neo4j 5.26 + APOC container
├── start.ps1                           # Windows launcher (http://127.0.0.1:8000)
└── .env.example                        # Environment variable template
```

---

## API Endpoints & UI Views

### Core REST & SSE APIs
| Endpoint | Purpose |
|---|---|
| `GET /api/health`, `GET /api/status` | Service health, Neo4j/FAISS stats, LLM chain & cached key status |
| `POST /api/ingest/file`, `/text`, `/url` | Ingest documents, raw text, or web pages |
| `GET /api/documents`, `DELETE /api/documents/{id}` | List or delete indexed documents across FAISS & Neo4j |
| `GET /api/demo/presets`, `POST /api/demo/load/{id}` | Load curated sample workspaces |
| `POST /api/query`, `POST /api/query/stream` | Standard JSON query or live SSE streaming answer |
| `POST /api/compare` | 3-way benchmark (`vector`, `graph`, `hybrid`) |
| `GET /api/graph`, `GET /api/graph/node/{id}` | Graph snapshot (with PageRank & communities) & node inspection |
| `POST /api/cypher`, `POST /api/neo4j/sync` | Read-only Cypher console & local-mirror-to-Neo4j sync |
| `POST /api/search/debug` | Raw RRF, dense, BM25, and entity similarity scores |
| `POST /api/config`, `POST /api/reset` | Runtime model/Neo4j configuration & workspace reset |

### Frontend Workspace Tabs
1. **Dashboard** — System metrics, Neo4j/LLM status, and recent activity
2. **Explore & Copilot** — Streaming SSE Q&A with pipeline trace and `[Chunk N]` citations
3. **Ingest Studio** — Drag-and-drop file/URL/text ingestion, demo presets, and Neo4j sync
4. **Knowledge Graph** — Interactive D3-Force graph canvas with node/edge inspection
5. **Compare Retrieval** — Side-by-side `Vector` vs `Graph` vs `Hybrid` arena
6. **Query Lab** — Read-only Cypher console and RRF/BM25/dense score debugger
7. **LLM & Stack** — Active model profiles and architecture overview
8. **Settings** — Runtime model, embedding provider, and Neo4j connection settings

---

## Quick Start

### 1. Configure Environment
```powershell
Copy-Item .env.example .env
```
Edit `.env` and set your `OPENROUTER_API_KEY`. Default embeddings run locally (`EMBEDDING_PROVIDER=local`) with zero API quota usage.

### 2. Start Neo4j via Docker *(Optional)*
```powershell
docker compose up -d
```
> If Neo4j is not running, KnowledgeMesh runs on its local NetworkX mirror (`./data/graph_store/graph_mirror.json`) and lets you sync to Neo4j anytime.

### 3. Install Dependencies & Build Frontend
```powershell
# Backend
python -m venv .venv
.\.venv\Scripts\pip.exe install -r backend\requirements.txt

# Frontend production bundle
cd frontend
npm install
npm run build
cd ..
```

### 4. Run the Application
```powershell
powershell -ExecutionPolicy Bypass -File .\start.ps1
```
Open **`http://127.0.0.1:8000`** in your browser.  
*(Optional Vite hot-reload dev server: run `cd frontend; npm run dev` and open `http://localhost:5173`.)*

### 5. Run Tests
```powershell
.\.venv\Scripts\python.exe -m unittest discover -s backend\tests -v
```

---