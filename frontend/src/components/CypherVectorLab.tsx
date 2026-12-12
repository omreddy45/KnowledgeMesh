import React, { useState } from 'react';
import { Play, RefreshCw, Search, Terminal } from 'lucide-react';
import { api } from '../api';

const CYPHER_PRESETS = [
  {
    label: 'Top Degree Entities',
    query: 'MATCH (e:Entity) RETURN e.id, e.name, e.type, e.degree ORDER BY e.degree DESC LIMIT 15',
  },
  {
    label: 'Filtered Systems (WHERE)',
    query: "MATCH (e:Entity) WHERE e.type = 'System' AND e.degree >= 2 RETURN e.name AS entity, e.degree AS degree ORDER BY e.degree DESC LIMIT 10",
  },
  {
    label: 'Knowledge Triples',
    query: 'MATCH (s:Entity)-[r]->(t:Entity) RETURN s.name, type(r) AS relation, t.name LIMIT 25',
  },
  {
    label: 'Graph Counts',
    query: 'MATCH (n:Entity) RETURN count(n) AS nodes',
  },
];

interface Props {
  neo4jConnected: boolean;
  onRefresh: () => Promise<void>;
}

export const CypherVectorLab: React.FC<Props> = ({ neo4jConnected, onRefresh }) => {
  const [cypher, setCypher] = useState(CYPHER_PRESETS[1].query);
  const [cypherResult, setCypherResult] = useState<{
    backend: string;
    note?: string;
    error?: string;
    rows: Array<Record<string, unknown>>;
    count: number;
  } | null>(null);
  const [cypherError, setCypherError] = useState<string | null>(null);
  const [syncMsg, setSyncMsg] = useState<string | null>(null);

  const [vecQuery, setVecQuery] = useState('');
  const [vecRes, setVecRes] = useState<{
    hybrid: Array<{ chunk_id: string; doc_title: string; text: string; rrf_score: number; dense_score: number; bm25_score: number }>;
    dense: Array<{ chunk_id: string; doc_title: string; text: string; score: number }>;
    bm25: Array<{ chunk_id: string; doc_title: string; text: string; score: number }>;
    entities: Array<{ id: string; name: string; type: string; score: number }>;
  } | null>(null);
  const [vecError, setVecError] = useState<string | null>(null);

  const handleRunCypher = async () => {
    setCypherError(null);
    try {
      const res = await api.runCypher(cypher);
      setCypherResult(res);
    } catch (err) {
      setCypherError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleSync = async () => {
    setSyncMsg(null);
    try {
      const res = await api.syncNeo4j();
      setSyncMsg(
        res.synced
          ? `Synced ${res.nodes} nodes and ${res.edges} edges to Neo4j.`
          : `Neo4j unavailable: ${res.error}`,
      );
      await onRefresh();
    } catch (err) {
      setSyncMsg(err instanceof Error ? err.message : String(err));
    }
  };

  const handleRunVectorDebug = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!vecQuery.trim()) return;
    setVecError(null);
    try {
      const res = await api.searchDebug(vecQuery.trim(), 5);
      setVecRes(res);
    } catch (err) {
      setVecError(err instanceof Error ? err.message : String(err));
    }
  };

  return (
    <div className="mx-auto flex h-full max-w-7xl flex-col gap-4">
      <div>
        <h1 className="text-xl font-semibold tracking-tight text-[#172B4D]">Query Lab</h1>
        <p className="mt-0.5 text-sm text-[#64748B]">
          Neo4j Cypher inspector and FAISS + BM25 search diagnostics
        </p>
      </div>

      <div className="grid min-h-0 flex-1 grid-cols-1 gap-5 lg:grid-cols-2">
        {/* Left: Neo4j Cypher Inspector */}
        <div className="km-card flex min-h-0 flex-col p-5">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#E2E8F0] pb-3">
            <div className="flex items-center gap-2">
              <Terminal className="h-4 w-4 text-[#2563EB]" />
              <h2 className="text-sm font-semibold text-[#172B4D]">Neo4j Cypher Inspector</h2>
            </div>
            <div className="flex items-center gap-2">
              <span
                className={`rounded px-2 py-0.5 text-[11px] font-medium ${
                  neo4jConnected
                    ? 'bg-emerald-50 text-emerald-700'
                    : 'bg-amber-50 text-amber-700'
                }`}
              >
                {neo4jConnected ? 'Neo4j Live' : 'Local Mirror Emulator'}
              </span>
              <button
                type="button"
                onClick={handleSync}
                className="inline-flex items-center gap-1 rounded border border-[#E2E8F0] bg-white px-2.5 py-1 text-[11px] font-medium text-[#172B4D] hover:bg-[#F8FAFC]"
              >
                <RefreshCw className="h-3 w-3" /> Sync Neo4j
              </button>
            </div>
          </div>

          {syncMsg && (
            <div className="mt-3 rounded border border-[#E2E8F0] bg-[#F8FAFC] px-3 py-1.5 text-xs text-[#172B4D]">
              {syncMsg}
            </div>
          )}

          <div className="mt-3 flex flex-wrap gap-1.5">
            {CYPHER_PRESETS.map((p) => (
              <button
                key={p.label}
                type="button"
                onClick={() => setCypher(p.query)}
                className="rounded border border-[#E2E8F0] bg-[#F8FAFC] px-2.5 py-1 text-[11px] font-medium text-[#475569] hover:border-[#2563EB] hover:text-[#172B4D]"
              >
                {p.label}
              </button>
            ))}
          </div>

          <textarea
            rows={4}
            value={cypher}
            onChange={(e) => setCypher(e.target.value)}
            className="mt-3 w-full rounded-md border border-[#E2E8F0] bg-[#F8FAFC] p-3 font-mono text-xs text-[#172B4D] outline-none focus:border-[#2563EB] focus:bg-white"
          />

          <div className="mt-2.5 flex justify-end">
            <button
              type="button"
              onClick={handleRunCypher}
              className="inline-flex items-center gap-1.5 rounded-md bg-[#2563EB] px-3.5 py-1.5 text-xs font-medium text-white hover:bg-[#1D4ED8]"
            >
              <Play className="h-3.5 w-3.5" /> Run Cypher
            </button>
          </div>

          {cypherError && (
            <div className="mt-3 rounded border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-700">
              {cypherError}
            </div>
          )}

          {cypherResult && (
            <div className="mt-3 min-h-0 flex-1 overflow-auto rounded-md border border-[#E2E8F0] bg-white">
              {cypherResult.note && (
                <div className="border-b border-[#E2E8F0] bg-amber-50 px-3 py-1.5 text-[11px] text-amber-800">
                  {cypherResult.note}
                </div>
              )}
              {cypherResult.error && (
                <div className="p-3 text-xs text-rose-700">{cypherResult.error}</div>
              )}
              {cypherResult.rows.length > 0 ? (
                <table className="w-full border-collapse text-left font-mono text-[11px]">
                  <thead>
                    <tr className="border-b border-[#E2E8F0] bg-[#F8FAFC] text-[#64748B]">
                      {Object.keys(cypherResult.rows[0]).map((col) => (
                        <th key={col} className="px-3 py-2 font-semibold">
                          {col}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#E2E8F0]">
                    {cypherResult.rows.map((row, idx) => (
                      <tr key={idx} className="text-[#172B4D] hover:bg-[#F8FAFC]">
                        {Object.values(row).map((val, cidx) => (
                          <td key={cidx} className="px-3 py-2">
                            {typeof val === 'object' ? JSON.stringify(val) : String(val)}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              ) : (
                <div className="p-4 text-center text-xs text-[#64748B]">0 rows returned.</div>
              )}
            </div>
          )}
        </div>

        {/* Right: FAISS + BM25 Search */}
        <div className="km-card flex min-h-0 flex-col p-5">
          <div className="flex items-center gap-2 border-b border-[#E2E8F0] pb-3">
            <Search className="h-4 w-4 text-[#2563EB]" />
            <h2 className="text-sm font-semibold text-[#172B4D]">FAISS + BM25 Vector Search</h2>
          </div>

          <form onSubmit={handleRunVectorDebug} className="mt-3 flex gap-2">
            <input
              value={vecQuery}
              onChange={(e) => setVecQuery(e.target.value)}
              placeholder="Enter query to inspect FAISS, BM25, and RRF scores..."
              className="flex-1 rounded-md border border-[#E2E8F0] bg-white px-3 py-2 text-xs text-[#172B4D] placeholder-[#94A3B8] outline-none focus:border-[#2563EB]"
            />
            <button
              type="submit"
              disabled={!vecQuery.trim()}
              className="rounded-md bg-[#2563EB] px-3.5 py-2 text-xs font-medium text-white hover:bg-[#1D4ED8] disabled:opacity-40"
            >
              Search
            </button>
          </form>

          {vecError && (
            <div className="mt-3 rounded border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-700">
              {vecError}
            </div>
          )}

          {vecRes ? (
            <div className="mt-4 min-h-0 flex-1 space-y-4 overflow-y-auto pr-1">
              {vecRes.entities.length > 0 && (
                <div>
                  <div className="mb-1.5 text-[11px] font-semibold uppercase tracking-wider text-[#64748B]">
                    Entity Vector Matches
                  </div>
                  <div className="flex flex-wrap gap-1.5">
                    {vecRes.entities.map((e) => (
                      <span
                        key={e.id}
                        className="rounded border border-[#BFDBFE] bg-[#EFF6FF] px-2.5 py-1 font-mono text-[11px] text-[#1D4ED8]"
                      >
                        {e.name} ({e.score})
                      </span>
                    ))}
                  </div>
                </div>
              )}

              <div>
                <div className="mb-1.5 text-[11px] font-semibold uppercase tracking-wider text-[#64748B]">
                  Hybrid RRF Chunks ({vecRes.hybrid.length})
                </div>
                <div className="overflow-x-auto rounded-md border border-[#E2E8F0]">
                  <table className="w-full border-collapse text-left text-xs">
                    <thead>
                      <tr className="border-b border-[#E2E8F0] bg-[#F8FAFC] text-[11px] font-semibold uppercase tracking-wider text-[#64748B]">
                        <th className="px-3 py-2">Document &amp; Excerpt</th>
                        <th className="px-3 py-2 text-right">RRF</th>
                        <th className="px-3 py-2 text-right">FAISS</th>
                        <th className="px-3 py-2 text-right">BM25</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-[#E2E8F0]">
                      {vecRes.hybrid.length === 0 ? (
                        <tr>
                          <td colSpan={4} className="px-3 py-6 text-center text-xs text-[#64748B]">
                            No matching chunks found.
                          </td>
                        </tr>
                      ) : (
                        vecRes.hybrid.map((item) => (
                          <tr key={item.chunk_id} className="align-top hover:bg-[#F8FAFC]">
                            <td className="px-3 py-2">
                              <div className="font-medium text-[#172B4D]">{item.doc_title}</div>
                              <div className="mt-0.5 line-clamp-2 text-[11px] text-[#475569]">
                                {item.text}
                              </div>
                            </td>
                            <td className="px-3 py-2 text-right font-mono text-[11px] text-[#172B4D]">
                              {item.rrf_score}
                            </td>
                            <td className="px-3 py-2 text-right font-mono text-[11px] text-[#475569]">
                              {item.dense_score}
                            </td>
                            <td className="px-3 py-2 text-right font-mono text-[11px] text-[#475569]">
                              {item.bm25_score}
                            </td>
                          </tr>
                        ))
                      )}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>
          ) : (
            <div className="flex flex-1 items-center justify-center text-xs text-[#64748B]">
              Run a query to inspect vector similarity and lexical scores.
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
