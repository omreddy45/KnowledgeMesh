from __future__ import annotations

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class EntityItem(BaseModel):
    id: str
    name: str
    type: str = "Concept"
    description: str = ""
    aliases: List[str] = Field(default_factory=list)
    degree: int = 0
    pagerank: float = 0.0
    community: int = 0
    doc_ids: List[str] = Field(default_factory=list)


class RelationItem(BaseModel):
    id: str
    source: str
    target: str
    source_name: str = ""
    target_name: str = ""
    type: str = "RELATED_TO"
    description: str = ""
    weight: float = 1.0
    doc_id: str = ""


class GraphSnapshot(BaseModel):
    nodes: List[EntityItem]
    edges: List[RelationItem]
    backend: str  # "neo4j" or "local_mirror"
    neo4j_connected: bool
    stats: Dict[str, Any] = Field(default_factory=dict)


class ChunkRecord(BaseModel):
    chunk_id: str
    doc_id: str
    doc_title: str
    chunk_index: int
    text: str
    token_estimate: int = 0
    entity_ids: List[str] = Field(default_factory=list)


class DocumentSummary(BaseModel):
    doc_id: str
    title: str
    source_type: str
    created_at: str
    chunk_count: int
    entity_count: int
    relation_count: int
    char_count: int


class IngestTextRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=200)
    text: str = Field(..., min_length=20)
    chunk_size: int = Field(default=650, ge=200, le=2000)
    chunk_overlap: int = Field(default=100, ge=0, le=500)
    extract_with_llm: bool = True


class IngestUrlRequest(BaseModel):
    url: str = Field(..., min_length=8)
    title: Optional[str] = None
    chunk_size: int = Field(default=650, ge=200, le=2000)
    chunk_overlap: int = Field(default=100, ge=0, le=500)
    extract_with_llm: bool = True


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=2)
    mode: str = Field(default="hybrid")  # "hybrid", "vector", "graph"
    top_k_chunks: int = Field(default=6, ge=1, le=20)
    top_k_entities: int = Field(default=5, ge=1, le=15)
    graph_hops: int = Field(default=2, ge=1, le=3)
    model: Optional[str] = None
    history: List[Dict[str, str]] = Field(default_factory=list)


class SearchDebugRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=6, ge=1, le=20)


class CypherRequest(BaseModel):
    query: str = Field(..., min_length=3)
    params: Dict[str, Any] = Field(default_factory=dict)


class ConfigUpdateRequest(BaseModel):
    openrouter_model: Optional[str] = None
    neo4j_uri: Optional[str] = None
    neo4j_user: Optional[str] = None
    neo4j_password: Optional[str] = None
    embedding_provider: Optional[str] = None
