from __future__ import annotations

from typing import Any, Dict

DEMO_PRESETS: Dict[str, Dict[str, Any]] = {
    "enterprise_microservices": {
        "id": "enterprise_microservices",
        "title": "Enterprise Cloud & Microservices Incident Mesh",
        "description": "4 enterprise architecture & SRE docs linking API Gateway, Auth, Redis, Kafka, Billing, and Runbooks.",
        "docs": [
            {
                "title": "Core Edge Routing & Identity Architecture",
                "text": (
                    "All external enterprise traffic enters through Kubernetes Ingress and is routed by the Envoy API Gateway. "
                    "Before forwarding requests to downstream microservices, Envoy API Gateway validates JWT sessions against the "
                    "Auth Service. For sub-millisecond session lookups and rate-limit counters, Auth Service depends critically "
                    "on the Redis Cluster."
                ),
                "graph": {
                    "entities": [
                        {"name": "Kubernetes Ingress", "type": "System", "description": "Cluster edge TLS termination and L7 ingress controller"},
                        {"name": "Envoy API Gateway", "type": "System", "description": "Central L7 proxy enforcing auth, rate limits, and routing"},
                        {"name": "Auth Service", "type": "System", "description": "Enterprise OAuth2/JWT token verification and RBAC microservice"},
                        {"name": "Redis Cluster", "type": "Technology", "description": "In-memory store holding session caches and sliding-window rate limits"},
                    ],
                    "relations": [
                        {"source": "Kubernetes Ingress", "relation": "ROUTES_TO", "target": "Envoy API Gateway", "description": "Forwards public HTTPS traffic into mesh"},
                        {"source": "Envoy API Gateway", "relation": "AUTHENTICATES_VIA", "target": "Auth Service", "description": "Validates bearer tokens on every edge call"},
                        {"source": "Auth Service", "relation": "DEPENDS_ON", "target": "Redis Cluster", "description": "Stores active JWT revocation lists and session cache"},
                    ],
                },
            },
            {
                "title": "Event-Driven Billing & Ledger Pipeline",
                "text": (
                    "Once authenticated by Envoy API Gateway, enterprise usage events are accepted by the Checkout Service and "
                    "published to the Kafka Event Bus. The Billing Engine consumes metering topics from Kafka Event Bus and "
                    "commits ACID invoices to the PostgreSQL Primary database."
                ),
                "graph": {
                    "entities": [
                        {"name": "Checkout Service", "type": "System", "description": "Order capture microservice behind Envoy API Gateway"},
                        {"name": "Kafka Event Bus", "type": "Technology", "description": "Distributed streaming backbone decoupling usage metering"},
                        {"name": "Billing Engine", "type": "System", "description": "Asynchronous invoice aggregation and rating worker"},
                        {"name": "PostgreSQL Primary", "type": "Technology", "description": "Relational system of record for financial ledger entries"},
                    ],
                    "relations": [
                        {"source": "Envoy API Gateway", "relation": "PROXIES_TO", "target": "Checkout Service", "description": "Routes /v2/checkout API calls"},
                        {"source": "Checkout Service", "relation": "PUBLISHES_TO", "target": "Kafka Event Bus", "description": "Emits order.completed metering events"},
                        {"source": "Billing Engine", "relation": "CONSUMES_FROM", "target": "Kafka Event Bus", "description": "Reads metering stream for invoice calculation"},
                        {"source": "Billing Engine", "relation": "WRITES_TO", "target": "PostgreSQL Primary", "description": "Persists finalized invoices and ledger rows"},
                    ],
                },
            },
            {
                "title": "Observability, SLA Alerts & Failover Runbook",
                "text": (
                    "Prometheus scrapes latency and error metrics from Envoy API Gateway, Auth Service, and Billing Engine. "
                    "When Redis Cluster eviction spikes above 5% or Auth Service P99 exceeds 250ms, Prometheus fires Alertmanager "
                    "incidents to PagerDuty Runbook RB-402, which instructs SREs to activate Envoy fail-open JWKS local caching."
                ),
                "graph": {
                    "entities": [
                        {"name": "Prometheus", "type": "Technology", "description": "Time-series monitoring scraper tracking microservice SLIs"},
                        {"name": "PagerDuty Runbook RB-402", "type": "Concept", "description": "Incident response procedure for Redis/Auth latency cascades"},
                        {"name": "JWKS Local Cache", "type": "Algorithm", "description": "In-process fallback verification mode inside Envoy API Gateway"},
                    ],
                    "relations": [
                        {"source": "Prometheus", "relation": "MONITORS", "target": "Redis Cluster", "description": "Tracks memory pressure and eviction rate"},
                        {"source": "Prometheus", "relation": "MONITORS", "target": "Auth Service", "description": "Alerts on P99 latency > 250ms"},
                        {"source": "Prometheus", "relation": "TRIGGERS", "target": "PagerDuty Runbook RB-402", "description": "Pages on-call SRE during auth cascade"},
                        {"source": "PagerDuty Runbook RB-402", "relation": "ACTIVATES", "target": "JWKS Local Cache", "description": "Bypasses Redis outage using signed public keys"},
                        {"source": "JWKS Local Cache", "relation": "PROTECTS", "target": "Envoy API Gateway", "description": "Keeps Checkout Service traffic flowing during Redis incident"},
                    ],
                },
            },
        ],
    },
    "graphrag_ai": {
        "id": "graphrag_ai",
        "title": "KnowledgeMesh GraphRAG & AI Architecture",
        "description": "3 technical specs covering Neo4j, FAISS, FastEmbed BGE, BM25 RRF, FastAPI, and OpenRouter.",
        "docs": [
            {
                "title": "Hybrid GraphRAG Architecture Blueprint",
                "text": (
                    "KnowledgeMesh combines dense semantic retrieval with explicit multi-hop Neo4j graph traversal. "
                    "FastAPI orchestrates asynchronous ingestion and SSE streaming query pipelines. "
                    "During indexing, FastEmbed generates 384-dimensional BAAI/bge-small-en-v1.5 embeddings, which are "
                    "L2-normalized and stored in FAISS IndexFlatIP for exact cosine similarity search.\n\n"
                    "Simultaneously, an LLM extracts typed entities and directional relationships using structured JSON outputs, "
                    "merging them into Neo4j via Cypher MERGE statements. Fuzzy entity resolution powered by RapidFuzz prevents "
                    "duplicate nodes across enterprise documents."
                ),
                "graph": {
                    "entities": [
                        {"name": "KnowledgeMesh", "type": "System", "description": "Hybrid Graph + RAG technical intelligence architecture"},
                        {"name": "FastAPI", "type": "Technology", "description": "Async Python web framework orchestrating ingestion and SSE streaming"},
                        {"name": "FAISS", "type": "Technology", "description": "Vector similarity library running IndexFlatIP cosine search"},
                        {"name": "FastEmbed", "type": "Technology", "description": "ONNX Runtime embedding engine running BGE locally"},
                        {"name": "BAAI/bge-small-en-v1.5", "type": "Model", "description": "384-dimensional dense retrieval embedding model"},
                        {"name": "Neo4j", "type": "Technology", "description": "Native property graph database storing entities and relationships via Cypher"},
                        {"name": "Cypher", "type": "Concept", "description": "Declarative graph query language used for MERGE and multi-hop traversal"},
                        {"name": "RapidFuzz", "type": "Algorithm", "description": "Fast string similarity engine used for canonical entity deduplication"},
                    ],
                    "relations": [
                        {"source": "FastAPI", "relation": "ORCHESTRATES", "target": "KnowledgeMesh", "description": "Handles async ingestion and query streaming"},
                        {"source": "KnowledgeMesh", "relation": "COMBINES", "target": "FAISS", "description": "Uses FAISS for dense vector similarity"},
                        {"source": "KnowledgeMesh", "relation": "COMBINES", "target": "Neo4j", "description": "Uses Neo4j for multi-hop relational reasoning"},
                        {"source": "FastEmbed", "relation": "RUNS", "target": "BAAI/bge-small-en-v1.5", "description": "Computes 384d embeddings on CPU via ONNX"},
                        {"source": "FAISS", "relation": "INDEXES", "target": "BAAI/bge-small-en-v1.5", "description": "Stores L2-normalized vectors in IndexFlatIP"},
                        {"source": "Neo4j", "relation": "QUERIED_WITH", "target": "Cypher", "description": "Uses Cypher MERGE and MATCH patterns"},
                        {"source": "RapidFuzz", "relation": "DEDUPLICATES", "target": "Neo4j", "description": "Resolves entity aliases before graph insertion"},
                    ],
                },
            },
            {
                "title": "Reciprocal Rank Fusion & Multi-Hop Retrieval",
                "text": (
                    "Pure dense vector retrieval struggles with exact service codes, acronyms, and multi-hop relational bridges. "
                    "To solve this, BM25 lexical scoring runs alongside FAISS dense search, and Reciprocal Rank Fusion (RRF) "
                    "merges both ranked lists using the formula 1 / (60 + rank).\n\n"
                    "Top-ranked chunks and entity-linked seeds then trigger a 2-hop neighborhood expansion in Neo4j, "
                    "discovering shortest bridge paths and PageRank central hub entities before synthesis."
                ),
                "graph": {
                    "entities": [
                        {"name": "BM25", "type": "Algorithm", "description": "Probabilistic lexical keyword ranking algorithm"},
                        {"name": "Reciprocal Rank Fusion", "type": "Algorithm", "description": "Score-agnostic rank aggregation combining FAISS and BM25"},
                        {"name": "PageRank", "type": "Algorithm", "description": "Graph centrality metric identifying influential hub entities"},
                        {"name": "Shortest Path Bridging", "type": "Algorithm", "description": "Graph traversal finding connecting chains between seed entities"},
                    ],
                    "relations": [
                        {"source": "Reciprocal Rank Fusion", "relation": "FUSES", "target": "FAISS", "description": "Merges dense semantic rankings"},
                        {"source": "Reciprocal Rank Fusion", "relation": "FUSES", "target": "BM25", "description": "Merges exact lexical keyword rankings"},
                        {"source": "Neo4j", "relation": "COMPUTES", "target": "Shortest Path Bridging", "description": "Finds 2-hop chains across seed nodes"},
                        {"source": "KnowledgeMesh", "relation": "RANKS_WITH", "target": "PageRank", "description": "Prioritizes high-centrality hub concepts"},
                    ],
                },
            },
            {
                "title": "OpenRouter LLM Routing & ERNIE 5.5 Flash",
                "text": (
                    "OpenRouter provides a unified gateway across frontier open-weight and proprietary LLMs. "
                    "For KnowledgeMesh triple extraction and grounded synthesis, ERNIE 5.5 Flash Preview (280B MoE) offers a "
                    "1,024,000-token context window, native structured_outputs JSON enforcement, and fast latency.\n\n"
                    "By pairing ERNIE 5.5 Flash with an automatic fallback chain including Gemma 4 31B Instruct and "
                    "Nemotron 3.5 Super VL, the pipeline remains resilient against upstream rate limits."
                ),
                "graph": {
                    "entities": [
                        {"name": "OpenRouter", "type": "System", "description": "Unified LLM routing gateway supporting OpenAI-compatible APIs"},
                        {"name": "ERNIE 5.5 Flash", "type": "Model", "description": "280B MoE LLM with 1M context and native structured JSON outputs"},
                        {"name": "Gemma 4 31B", "type": "Model", "description": "Google DeepMind 31B dense instruction model used as Fallback #1"},
                        {"name": "Nemotron 3.5 Super VL", "type": "Model", "description": "NVIDIA 120B/12B MoE model with 1M context window"},
                    ],
                    "relations": [
                        {"source": "OpenRouter", "relation": "HOSTS", "target": "ERNIE 5.5 Flash", "description": "Primary LLM for KnowledgeMesh extraction and synthesis"},
                        {"source": "OpenRouter", "relation": "HOSTS", "target": "Gemma 4 31B", "description": "Fallback #1 dense reasoning model"},
                        {"source": "OpenRouter", "relation": "HOSTS", "target": "Nemotron 3.5 Super VL", "description": "Fallback #2 long-context MoE model"},
                        {"source": "ERNIE 5.5 Flash", "relation": "POWERS", "target": "KnowledgeMesh", "description": "Extracts Neo4j triples and streams grounded answers"},
                    ],
                },
            },
        ],
    },
    "security_compliance": {
        "id": "security_compliance",
        "title": "Enterprise Zero-Trust & SOC2 Security Mesh",
        "description": "Interconnected security architecture linking SSO, OPA RBAC, Vault KMS, Service Mesh, and SIEM.",
        "docs": [
            {
                "title": "Zero-Trust Identity & Policy Enforcement",
                "text": (
                    "Enterprise workforce authentication is anchored by Okta SSO IdP issuing short-lived OIDC assertions. "
                    "Every service-to-service call inside the Envoy Service Mesh carries mTLS certificates rotated hourly by "
                    "HashiCorp Vault KMS and is authorized by the Open Policy Agent (OPA) Engine before touching customer data."
                ),
                "graph": {
                    "entities": [
                        {"name": "Okta SSO IdP", "type": "System", "description": "Enterprise identity provider issuing OIDC/SAML tokens"},
                        {"name": "Envoy Service Mesh", "type": "System", "description": "Sidecar proxy mesh enforcing mutual TLS across pods"},
                        {"name": "HashiCorp Vault KMS", "type": "Technology", "description": "Secrets manager and PKI issuing ephemeral mTLS certs"},
                        {"name": "OPA Policy Engine", "type": "Technology", "description": "Declarative Rego authorization engine for RBAC/ABAC"},
                    ],
                    "relations": [
                        {"source": "Okta SSO IdP", "relation": "ISSUES_TOKENS_TO", "target": "OPA Policy Engine", "description": "Provides user group claims for authorization"},
                        {"source": "HashiCorp Vault KMS", "relation": "ISSUES_CERTS_TO", "target": "Envoy Service Mesh", "description": "Rotates mTLS workload certificates hourly"},
                        {"source": "Envoy Service Mesh", "relation": "ENFORCES", "target": "OPA Policy Engine", "description": "Checks fine-grained RBAC rules per API route"},
                    ],
                },
            },
            {
                "title": "SOC2 Audit Pipeline & SIEM Correlation",
                "text": (
                    "OPA Policy Engine decisions and HashiCorp Vault KMS key-access events stream to the Immutable Audit Log, "
                    "which feeds the Enterprise SIEM for real-time SOC2 Type II compliance reporting and anomaly detection."
                ),
                "graph": {
                    "entities": [
                        {"name": "Immutable Audit Log", "type": "System", "description": "Append-only WORM storage for cryptographic audit trails"},
                        {"name": "Enterprise SIEM", "type": "System", "description": "Security analytics platform detecting anomalous access"},
                        {"name": "SOC2 Type II", "type": "Concept", "description": "Enterprise security compliance standard audited continuously"},
                    ],
                    "relations": [
                        {"source": "OPA Policy Engine", "relation": "LOGS_TO", "target": "Immutable Audit Log", "description": "Records every allow/deny policy decision"},
                        {"source": "HashiCorp Vault KMS", "relation": "LOGS_TO", "target": "Immutable Audit Log", "description": "Records secret lease and rotation events"},
                        {"source": "Immutable Audit Log", "relation": "FEEDS", "target": "Enterprise SIEM", "description": "Streams signed events for threat correlation"},
                        {"source": "Enterprise SIEM", "relation": "EVIDENCES", "target": "SOC2 Type II", "description": "Generates automated continuous compliance controls"},
                    ],
                },
            },
        ],
    },
}
