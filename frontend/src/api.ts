import type {
  CompareResponse,
  DemoPreset,
  DocumentMeta,
  GraphSnapshot,
  RetrievedChunk,
  SubgraphContext,
  SystemStatus,
} from './types';

async function apiJson<T>(url: string, init?: RequestInit, timeoutMs = 45000): Promise<T> {
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), timeoutMs);
  let res: Response;
  try {
    res = await fetch(url, { ...init, signal: controller.signal });
  } catch (err) {
    if (err instanceof DOMException && err.name === 'AbortError') {
      throw new Error(`Request timed out after ${Math.round(timeoutMs / 1000)}s (${url}). The backend may still be busy with LLM synthesis.`);
    }
    const msg = err instanceof Error ? err.message : String(err);
    throw new Error(`Network request failed (${url}): ${msg}. Verify the FastAPI backend is running.`);
  } finally {
    window.clearTimeout(timer);
  }

  if (!res.ok) {
    const errText = await res.text();
    let msg = errText;
    try {
      const parsed = JSON.parse(errText);
      msg = parsed.detail || errText;
    } catch {
      // keep raw
    }
    throw new Error(msg || `HTTP ${res.status}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  getStatus: () => apiJson<SystemStatus>('/api/status'),
  getGraph: (limit = 250) => apiJson<GraphSnapshot>(`/api/graph?limit=${limit}`),
  getNodeDetails: (nodeId: string) =>
    apiJson<{
      node: Record<string, unknown>;
      neighborhood: SubgraphContext;
      linked_chunks: Array<{ chunk_id: string; doc_title: string; text: string }>;
    }>(`/api/graph/node/${encodeURIComponent(nodeId)}`),

  getDocuments: () => apiJson<{ documents: DocumentMeta[] }>('/api/documents'),
  getDemoPresets: () => apiJson<{ presets: DemoPreset[] }>('/api/demo/presets'),

  loadDemoPreset: (presetId: string, useLlm = false) =>
    apiJson<{ status: string; documents: DocumentMeta[] }>(
      `/api/demo/load/${encodeURIComponent(presetId)}?use_llm=${useLlm}`,
      { method: 'POST' },
      useLlm ? 180000 : 45000,
    ),

  ingestText: (payload: {
    title: string;
    text: string;
    chunk_size: number;
    chunk_overlap: number;
    extract_with_llm: boolean;
  }) =>
    apiJson<{ status: string; document: DocumentMeta }>(
      '/api/ingest/text',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      },
      180000,
    ),

  ingestUrl: (payload: {
    url: string;
    title?: string;
    chunk_size: number;
    chunk_overlap: number;
    extract_with_llm?: boolean;
  }) =>
    apiJson<{ status: string; document: DocumentMeta }>(
      '/api/ingest/url',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      },
      180000,
    ),

  ingestFile: (file: File, chunkSize = 650, chunkOverlap = 100, extractWithLlm = true) => {
    const fd = new FormData();
    fd.append('file', file);
    fd.append('chunk_size', String(chunkSize));
    fd.append('chunk_overlap', String(chunkOverlap));
    fd.append('extract_with_llm', String(extractWithLlm));
    return apiJson<{ status: string; document: DocumentMeta }>(
      '/api/ingest/file',
      {
        method: 'POST',
        body: fd,
      },
      180000,
    );
  },

  deleteDocument: (docId: string) =>
    apiJson<{ status: string }>(`/api/documents/${encodeURIComponent(docId)}`, {
      method: 'DELETE',
    }),

  resetWorkspace: () => apiJson<{ status: string }>('/api/reset', { method: 'POST' }),

  compareModes: (payload: { question: string; graph_hops: number; top_k_chunks: number; model?: string }) =>
    apiJson<CompareResponse>(
      '/api/compare',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      },
      90000
    ),

  searchDebug: (query: string, topK = 6) =>
    apiJson<{
      hybrid: Array<{ chunk_id: string; doc_title: string; text: string; rrf_score: number; dense_score: number; bm25_score: number }>;
      dense: Array<{ chunk_id: string; doc_title: string; text: string; score: number }>;
      bm25: Array<{ chunk_id: string; doc_title: string; text: string; score: number }>;
      entities: Array<{ id: string; name: string; type: string; score: number }>;
    }>('/api/search/debug', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ query, top_k: topK }),
    }),

  runCypher: (query: string) =>
    apiJson<{ backend: string; note?: string; error?: string; rows: Array<Record<string, unknown>>; count: number }>(
      '/api/cypher',
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ query }),
      },
    ),

  syncNeo4j: () =>
    apiJson<{ synced: boolean; nodes?: number; edges?: number; error?: string }>('/api/neo4j/sync', {
      method: 'POST',
    }),

  updateConfig: (payload: {
    openrouter_model?: string;
    neo4j_uri?: string;
    neo4j_user?: string;
    neo4j_password?: string;
    embedding_provider?: string;
  }) =>
    apiJson<{
      status: string;
      active_model: string;
      embedding_provider: string;
      neo4j_connected: boolean;
      neo4j_error?: string | null;
      persisted_fields?: string[];
      runtime_only_fields?: string[];
      warning?: string | null;
    }>('/api/config', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }),

  streamQuery: async (
    payload: {
      question: string;
      mode: string;
      graph_hops: number;
      top_k_chunks: number;
      model?: string;
      history: Array<{ role: string; content: string }>;
    },
    handlers: {
      onStep?: (ev: { stage: string; status: string; label: string }) => void;
      onContext?: (ev: { retrieval_ms: number; chunks: RetrievedChunk[]; subgraph: SubgraphContext }) => void;
      onModel?: (model: string) => void;
      onToken?: (text: string) => void;
      onDone?: (ev: { model: string; llm_ms: number; retrieval_ms: number }) => void;
      onError?: (msg: string) => void;
    },
  ) => {
    const controller = new AbortController();
    const timer = window.setTimeout(() => controller.abort(), 90000);
    let res: Response;
    try {
      res = await fetch('/api/query/stream', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
        signal: controller.signal,
      });
    } catch (err) {
      window.clearTimeout(timer);
      if (err instanceof DOMException && err.name === 'AbortError') {
        throw new Error('Streaming query timed out after 90s. The backend or LLM provider may be overloaded.');
      }
      const msg = err instanceof Error ? err.message : String(err);
      throw new Error(`Network request failed (/api/query/stream): ${msg}. Verify the FastAPI backend is running.`);
    }

    if (!res.ok || !res.body) {
      window.clearTimeout(timer);
      const errText = await res.text().catch(() => '');
      throw new Error(errText || `Query failed (${res.status})`);
    }
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = '';
    let terminalSeen = false;

    const processLine = (rawLine: string) => {
      const line = rawLine.trim();
      if (!line.startsWith('data:')) return;
      const jsonStr = line.slice(5).trim();
      if (!jsonStr) return;
      try {
        const ev = JSON.parse(jsonStr);
        if (ev.type === 'step') handlers.onStep?.(ev);
        else if (ev.type === 'context') handlers.onContext?.(ev);
        else if (ev.type === 'model') handlers.onModel?.(ev.model);
        else if (ev.type === 'token') handlers.onToken?.(ev.text);
        else if (ev.type === 'done') {
          terminalSeen = true;
          handlers.onDone?.(ev);
        } else if (ev.type === 'error') {
          terminalSeen = true;
          handlers.onError?.(ev.message);
        }
      } catch {
        // ignore malformed keepalive
      }
    };

    try {
      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split('\n');
        buffer = lines.pop() || '';
        for (const rawLine of lines) {
          processLine(rawLine);
        }
      }
      if (buffer.trim()) {
        processLine(buffer);
      }
      if (!terminalSeen) {
        handlers.onError?.('Stream ended unexpectedly before completion.');
      }
    } finally {
      window.clearTimeout(timer);
    }
  },
};