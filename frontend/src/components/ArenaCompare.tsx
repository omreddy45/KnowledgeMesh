import React, { useState } from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import { GitBranch, Layers, Loader2, Play, Sparkles } from 'lucide-react';
import { api } from '../api';
import type { CompareModeResult, CompareResponse, GraphSnapshot } from '../types';

interface Props {
  graph: GraphSnapshot | null;
  activeModel: string;
}

export const ArenaCompare: React.FC<Props> = ({ activeModel }) => {
  const [question, setQuestion] = useState('');
  const [hops, setHops] = useState(2);
  const [loading, setLoading] = useState(false);
  const [data, setData] = useState<CompareResponse | null>(null);
  const [historicalData, setHistoricalData] = useState<CompareResponse | null>(null);
  const [showHistorical, setShowHistorical] = useState(false);
  const [expandedGraphPanels, setExpandedGraphPanels] = useState<Record<string, boolean>>({});
  const [error, setError] = useState<string | null>(null);

  const handleRun = async (e?: React.FormEvent) => {
    e?.preventDefault();
    const q = question.trim();
    if (!q || loading) return;

    if (data) {
      setHistoricalData(data);
    }
    setData(null);
    setShowHistorical(false);
    setLoading(true);
    setError(null);
    try {
      const res = await api.compareModes({
        question: q,
        graph_hops: hops,
        top_k_chunks: 6,
        model: activeModel || undefined,
      });
      setData(res);
      setHistoricalData(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  };

  const activeResults = data ?? (showHistorical ? historicalData : null);

  const columns: Array<{
    key: 'vector' | 'graph' | 'hybrid';
    title: string;
    subtitle: string;
    icon: React.ElementType;
  }> = [
    {
      key: 'vector',
      title: '1. Pure RAG',
      subtitle: 'FAISS IndexFlatIP + BM25 RRF',
      icon: Layers,
    },
    {
      key: 'graph',
      title: '2. Pure Knowledge Graph',
      subtitle: `Neo4j ${hops}-Hop Subgraph`,
      icon: GitBranch,
    },
    {
      key: 'hybrid',
      title: '3. KnowledgeMesh Hybrid',
      subtitle: 'Graph + Vector Retrieval',
      icon: Sparkles,
    },
  ];

  return (
    <div className="mx-auto flex h-full max-w-7xl flex-col gap-4">
      {/* Header & Query Input */}
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold tracking-tight text-[#172B4D]">Compare Retrieval</h1>
          <p className="mt-0.5 text-sm text-[#64748B]">
            Side-by-side comparison across Pure RAG, Pure Knowledge Graph, and Hybrid
          </p>
        </div>

        <div className="flex items-center gap-1.5">
          <span className="text-xs text-[#64748B]">Graph Depth:</span>
          {[1, 2, 3].map((h) => (
            <button
              key={h}
              type="button"
              onClick={() => setHops(h)}
              className={`rounded px-2.5 py-1 font-mono text-xs font-medium ${
                hops === h
                  ? 'bg-[#2563EB] text-white'
                  : 'border border-[#E2E8F0] bg-white text-[#64748B] hover:text-[#172B4D]'
              }`}
            >
              {h}H
            </button>
          ))}
        </div>
      </div>

      <div className="km-card p-4">
        <form onSubmit={handleRun} className="flex flex-col gap-2 sm:flex-row">
          <input
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            placeholder="Enter a technical question to compare all three retrieval pipelines..."
            className="flex-1 rounded-md border border-[#E2E8F0] bg-white px-3.5 py-2 text-xs text-[#172B4D] placeholder-[#94A3B8] outline-none focus:border-[#2563EB]"
          />
          <button
            type="submit"
            disabled={loading || !question.trim()}
            className="inline-flex shrink-0 items-center justify-center gap-1.5 rounded-md bg-[#2563EB] px-4 py-2 text-xs font-medium text-white transition hover:bg-[#1D4ED8] disabled:opacity-40"
          >
            {loading ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Play className="h-3.5 w-3.5" />}
            {loading ? 'Running...' : 'Run Comparison'}
          </button>
        </form>

        {error && (
          <div className="mt-3 flex flex-wrap items-center justify-between gap-2 rounded border border-rose-200 bg-rose-50 px-3 py-2 text-xs text-rose-700">
            <span>{error}</span>
            {historicalData && (
              <button
                type="button"
                onClick={() => setShowHistorical((prev) => !prev)}
                className="rounded border border-rose-300 bg-white px-2 py-0.5 text-[11px] font-medium text-rose-700 hover:bg-rose-100"
              >
                {showHistorical ? 'Hide previous result' : `View previous result ("${historicalData.question.slice(0, 40)}")`}
              </button>
            )}
          </div>
        )}

        {!data && showHistorical && historicalData && (
          <div className="mt-2 rounded border border-amber-200 bg-amber-50 px-3 py-1.5 text-[11px] text-amber-800">
            Showing historical comparison results from earlier query: &ldquo;{historicalData.question}&rdquo; (not the failed query above).
          </div>
        )}
      </div>

      {/* Three Comparison Panels */}
      <div className="grid min-h-0 flex-1 grid-cols-1 gap-4 lg:grid-cols-3">
        {columns.map((col) => {
          const Icon = col.icon;
          const res: CompareModeResult | undefined = activeResults?.results?.[col.key];
          return (
            <div key={col.key} className="km-card flex min-h-0 flex-col overflow-hidden">
              <div className="border-b border-[#E2E8F0] bg-[#F8FAFC] px-4 py-3">
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <Icon className="h-4 w-4 text-[#2563EB]" />
                    <span className="text-xs font-semibold text-[#172B4D]">{col.title}</span>
                  </div>
                  {res && !res.error && (
                    <span className="font-mono text-[10px] text-[#64748B]">
                      {res.retrieval_ms ?? '—'}ms ret · {res.llm_ms ?? '—'}ms llm
                    </span>
                  )}
                </div>
                <div className="mt-0.5 text-[11px] text-[#64748B]">{col.subtitle}</div>

                {res && !res.error && (
                  <div className="mt-2 flex flex-wrap gap-1.5 font-mono text-[10px]">
                    {res.retrieval_skipped && (
                      <span className="rounded border border-slate-300 bg-slate-100 px-2 py-0.5 text-[#475569]">
                        {res.note || 'Retrieval skipped'}
                      </span>
                    )}
                    <span className="rounded border border-[#E2E8F0] bg-white px-2 py-0.5 text-[#172B4D]">
                      Chunks: {res.chunk_count ?? 0}
                    </span>
                    <span className="rounded border border-[#E2E8F0] bg-white px-2 py-0.5 text-[#172B4D]">
                      Nodes: {res.node_count ?? 0}
                    </span>
                    <span className="rounded border border-[#E2E8F0] bg-white px-2 py-0.5 text-[#172B4D]">
                      Edges: {res.edge_count ?? 0}
                    </span>
                  </div>
                )}
              </div>

              <div className="flex-1 overflow-y-auto p-4">
                {loading ? (
                  <div className="flex h-32 items-center justify-center gap-2 text-xs text-[#64748B]">
                    <Loader2 className="h-4 w-4 animate-spin text-[#2563EB]" />
                    Running...
                  </div>
                ) : res ? (
                  <div className="space-y-3">
                    {res.error ? (
                      <div className="rounded border border-rose-200 bg-rose-50 p-2.5 text-xs text-rose-700">
                        {res.error}
                      </div>
                    ) : (
                      <>
                        {res.paths && res.paths.length > 0 && (
                          <div className="rounded border border-emerald-200 bg-emerald-50 p-2.5 font-mono text-[10px] text-emerald-900">
                            <div className="mb-1 font-sans text-[10px] font-semibold uppercase tracking-wider text-emerald-800">
                              Bridge Paths
                            </div>
                            {res.paths.slice(0, 3).map((p, idx) => (
                              <div key={idx}>{p.join(' -> ')}</div>
                            ))}
                          </div>
                        )}

                        <div className="prose prose-slate max-w-none text-xs leading-relaxed text-[#172B4D] prose-strong:text-[#172B4D]">
                          <ReactMarkdown remarkPlugins={[remarkGfm]}>{res.answer}</ReactMarkdown>
                        </div>

                        {res.chunks && res.chunks.length > 0 && (
                          <div className="border-t border-[#E2E8F0] pt-2.5">
                            <div className="mb-1.5 text-[10px] font-semibold uppercase tracking-wider text-[#64748B]">
                              Retrieved Sources ({res.chunks.length})
                            </div>
                            <div className="space-y-1.5">
                              {res.chunks.slice(0, 4).map((ch) => (
                                <div
                                  key={ch.chunk_id}
                                  className="rounded border border-[#E2E8F0] bg-[#F8FAFC] p-2 text-[11px]"
                                >
                                  <div className="flex items-center justify-between gap-2 font-medium text-[#172B4D]">
                                    <span className="truncate">{ch.citation} · {ch.doc_title}</span>
                                    <span className="shrink-0 font-mono text-[10px] text-[#64748B]">
                                      RRF {ch.rrf_score}
                                    </span>
                                  </div>
                                </div>
                              ))}
                            </div>
                          </div>
                        )}

                        {res.subgraph && res.subgraph.nodes && res.subgraph.nodes.length > 0 && (
                          <div className="border-t border-[#E2E8F0] pt-2.5">
                            <div className="mb-1.5 flex items-center justify-between gap-2">
                              <span className="text-[10px] font-semibold uppercase tracking-wider text-[#64748B]">
                                Graph Entities ({res.subgraph.nodes.length} nodes · {res.subgraph.edges?.length ?? 0} edges)
                              </span>
                              {res.subgraph.nodes.length > 0 && (
                                <button
                                  type="button"
                                  onClick={() =>
                                    setExpandedGraphPanels((prev) => ({ ...prev, [col.key]: !prev[col.key] }))
                                  }
                                  className="text-[10px] font-medium text-[#2563EB] hover:underline"
                                >
                                  {expandedGraphPanels[col.key] ? 'Collapse' : 'Inspect Graph'}
                                </button>
                              )}
                            </div>

                            <div className="flex flex-wrap gap-1">
                              {res.subgraph.nodes.slice(0, expandedGraphPanels[col.key] ? 24 : 10).map((node) => (
                                <span
                                  key={node.id}
                                  title={node.description || node.type}
                                  className="rounded border border-[#BFDBFE] bg-[#EFF6FF] px-1.5 py-0.5 text-[10px] font-medium text-[#1D4ED8]"
                                >
                                  {node.name}
                                </span>
                              ))}
                              {!expandedGraphPanels[col.key] && res.subgraph.nodes.length > 10 && (
                                <span className="px-1 py-0.5 text-[10px] text-[#64748B]">
                                  +{res.subgraph.nodes.length - 10} more
                                </span>
                              )}
                            </div>

                            {expandedGraphPanels[col.key] && res.subgraph.edges && res.subgraph.edges.length > 0 && (
                              <div className="mt-2 space-y-1">
                                {res.subgraph.edges.slice(0, 8).map((ed) => (
                                  <div
                                    key={ed.id}
                                    className="rounded border border-[#E2E8F0] bg-[#F8FAFC] px-2 py-1 font-mono text-[10px] text-[#475569]"
                                  >
                                    {ed.source_name} -[:{ed.type}]-&gt; {ed.target_name}
                                  </div>
                                ))}
                              </div>
                            )}
                          </div>
                        )}
                      </>
                    )}
                  </div>
                ) : (
                  <div className="flex h-32 items-center justify-center text-center text-xs text-[#64748B]">
                    Enter a question above and click Run Comparison.
                  </div>
                )}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
};
