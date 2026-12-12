export interface EntityNode {
  id: string;
  name: string;
  type: string;
  description: string;
  aliases: string[];
  degree: number;
  pagerank: number;
  community: number;
  doc_ids: string[];
}

export interface RelationEdge {
  id: string;
  source: string;
  target: string;
  source_name: string;
  target_name: string;
  type: string;
  description: string;
  weight: number;
  doc_id: string;
}

export interface GraphSnapshot {
  nodes: EntityNode[];
  edges: RelationEdge[];
  backend: 'neo4j' | 'local_mirror';
  neo4j_connected: boolean;
  stats: {
    total_nodes: number;
    total_edges: number;
    entity_types: Record<string, number>;
    neo4j_uri: string;
    neo4j_error?: string | null;
  };
}

export interface DocumentMeta {
  doc_id: string;
  title: string;
  source_type: string;
  created_at: string;
  chunk_count: number;
  actual_chunk_count?: number;
  vector_indexed?: boolean;
  vector_status?: string;
  graph_status?: string;
  graph_error?: string | null;
  entity_count: number;
  relation_count: number;
  char_count: number;
  extractor_model?: string;
}

export interface RetrievedChunk {
  citation: string;
  chunk_id: string;
  doc_id: string;
  doc_title: string;
  chunk_index: number;
  text: string;
  rrf_score: number;
  dense_score: number;
  bm25_score: number;
  entity_ids: string[];
}

export interface SubgraphContext {
  seed_ids: string[];
  nodes: EntityNode[];
  edges: RelationEdge[];
  paths: string[][];
  cypher_used: string;
}

export interface ChatMessage {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  mode?: string;
  model?: string;
  retrieval_ms?: number;
  llm_ms?: number;
  chunks?: RetrievedChunk[];
  subgraph?: SubgraphContext;
  steps?: { stage: string; label: string; status: string }[];
  streaming?: boolean;
}

export interface ModelProfile {
  id: string;
  name: string;
  params: string;
  context: number;
  structured_outputs: boolean;
  role: string;
  verdict: string;
  reason: string;
}

export interface SystemStatus {
  neo4j: {
    connected: boolean;
    uri: string;
    user?: string;
    backend: 'neo4j' | 'local_mirror';
    error?: string | null;
  };
  vector_store: {
    total_documents: number;
    total_chunks: number;
    faiss_chunk_vectors: number;
    faiss_entity_vectors: number;
    embedding_dimension: number;
    embedding_provider: string;
    embedding_model: string;
    integrity_ok?: boolean;
  };
  embedding?: {
    provider: string;
    model: string;
    dimension: number;
    ready: boolean;
    error?: string | null;
  };
  graph_stats: {
    nodes: number;
    edges: number;
  };
  llm: {
    active_model: string;
    fallback_models: string[];
    model_profiles: ModelProfile[];
    openrouter_key: Record<string, unknown>;
  };
  config_meta?: {
    persisted_fields: string[];
    runtime_only_fields: string[];
    persisted_file: string;
    secrets_policy: string;
  };
}

export interface DemoPreset {
  id: string;
  title: string;
  description: string;
  doc_count: number;
}

export interface CompareModeResult {
  mode: 'vector' | 'graph' | 'hybrid';
  intent?: string;
  retrieval_skipped?: boolean;
  note?: string;
  answer: string;
  model?: string;
  retrieval_ms?: number;
  llm_ms?: number;
  chunk_count?: number;
  node_count?: number;
  edge_count?: number;
  paths?: string[][];
  chunks?: RetrievedChunk[];
  subgraph?: SubgraphContext;
  error?: string;
}

export interface CompareResponse {
  question: string;
  intent?: string;
  results: {
    vector: CompareModeResult;
    graph: CompareModeResult;
    hybrid: CompareModeResult;
  };
}
