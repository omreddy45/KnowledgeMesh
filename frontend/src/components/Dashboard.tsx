import React, { useMemo } from 'react';
import {
  ArrowUpRight,
  CheckCircle2,
  Clock,
  Database,
  FileText,
  GitFork,
  Layers,
  MessageSquare,
  Network,
  Scale,
  Upload,
} from 'lucide-react';
import type { DocumentMeta, GraphSnapshot, SystemStatus } from '../types';
import type { NavTab } from './Sidebar';

export interface ActivityEntry {
  id: string;
  title: string;
  detail: string;
  timestamp: string;
  status: 'indexed' | 'info' | 'error';
}

interface DashboardProps {
  status: SystemStatus | null;
  graph: GraphSnapshot | null;
  documents: DocumentMeta[];
  sessionActivity: ActivityEntry[];
  loading: boolean;
  onNavigate: (tab: NavTab) => void;
}

function formatDate(iso: string): string {
  if (!iso) return '—';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleDateString(undefined, {
    month: 'short',
    day: 'numeric',
    year: 'numeric',
  });
}

function formatDateTime(iso: string): string {
  if (!iso) return '—';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleString(undefined, {
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
  });
}

export const Dashboard: React.FC<DashboardProps> = ({
  status,
  graph,
  documents,
  sessionActivity,
  loading,
  onNavigate,
}) => {
  const userDocsCount = useMemo(
    () => documents.filter((d) => d.source_type !== 'demo').length,
    [documents],
  );
  const demoDocsCount = useMemo(
    () => documents.filter((d) => d.source_type === 'demo').length,
    [documents],
  );

  const totalDocs = status ? status.vector_store.total_documents : null;
  const totalEntities = status ? status.graph_stats.nodes : graph ? graph.nodes.length : null;
  const totalRelations = status ? status.graph_stats.edges : graph ? graph.edges.length : null;
  const totalChunks = status ? status.vector_store.total_chunks : null;
  const faissVectors = status ? status.vector_store.faiss_chunk_vectors : null;

  const recentDocs = useMemo(() => documents.slice(0, 6), [documents]);

  const previewGraph = useMemo(() => {
    if (!graph || graph.nodes.length === 0) {
      return { nodes: [], edges: [] };
    }
    const topNodes = [...graph.nodes]
      .sort((a, b) => b.degree - a.degree)
      .slice(0, 16);
    const idSet = new Set(topNodes.map((n) => n.id));
    const w = 360;
    const h = 180;
    const cx = w / 2;
    const cy = h / 2;

    const positioned = topNodes.map((node, idx) => {
      if (idx === 0 && topNodes.length > 3) {
        return { ...node, x: cx, y: cy };
      }
      const ringIdx = topNodes.length > 3 ? idx - 1 : idx;
      const ringTotal = topNodes.length > 3 ? topNodes.length - 1 : topNodes.length;
      const angle = (ringIdx / Math.max(1, ringTotal)) * Math.PI * 2 - Math.PI / 2;
      const rx = idx % 2 === 0 ? 128 : 82;
      const ry = idx % 2 === 0 ? 64 : 44;
      return {
        ...node,
        x: cx + Math.cos(angle) * rx,
        y: cy + Math.sin(angle) * ry,
      };
    });

    const posMap = new Map(positioned.map((n) => [n.id, n]));
    const edges = graph.edges
      .filter((e) => idSet.has(e.source) && idSet.has(e.target))
      .slice(0, 24)
      .map((e) => ({
        id: e.id,
        source: posMap.get(e.source)!,
        target: posMap.get(e.target)!,
      }))
      .filter((e) => e.source && e.target);

    return { nodes: positioned, edges };
  }, [graph]);

  const activityItems = useMemo<ActivityEntry[]>(() => {
    const docItems: ActivityEntry[] = documents.slice(0, 5).map((doc) => {
      const actualChunks = doc.actual_chunk_count ?? doc.chunk_count;
      const hasVectors = doc.vector_indexed ?? (faissVectors !== null && faissVectors > 0 && actualChunks > 0);
      const tag = doc.source_type === 'demo' ? ' [Demo]' : '';
      return {
        id: `doc_${doc.doc_id}`,
        title: `${hasVectors ? 'Indexed' : 'Recorded'} "${doc.title}"${tag}`,
        detail: `${actualChunks} chunks · ${doc.entity_count} entities · ${doc.source_type.toUpperCase()}`,
        timestamp: doc.created_at,
        status: doc.chunk_count === 0 ? 'info' : hasVectors ? 'indexed' : 'error',
      };
    });

    return [...sessionActivity, ...docItems]
      .sort((a, b) => new Date(b.timestamp).getTime() - new Date(a.timestamp).getTime())
      .slice(0, 6);
  }, [documents, sessionActivity, faissVectors]);

  const neo4jConnected = Boolean(status?.neo4j.connected);
  const keyConfigured = Boolean(status?.llm.openrouter_key?.configured);
  const keyError = status?.llm.openrouter_key?.error as string | undefined;

  const metrics: Array<{
    label: string;
    value: number | null;
    note?: string;
    icon: React.ElementType;
  }> = [
    {
      label: 'Documents',
      value: totalDocs,
      note:
        documents.length > 0
          ? `${userDocsCount} user · ${demoDocsCount} demo`
          : undefined,
      icon: FileText,
    },
    { label: 'Entities', value: totalEntities, icon: Network },
    { label: 'Relationships', value: totalRelations, icon: GitFork },
    {
      label: 'Indexed Chunks',
      value: totalChunks,
      note: status ? `${status.vector_store.faiss_chunk_vectors} FAISS vectors` : undefined,
      icon: Layers,
    },
  ];

  const quickActions: Array<{
    label: string;
    tab: NavTab;
    icon: React.ElementType;
    primary?: boolean;
  }> = [
    { label: 'Upload Documents', tab: 'ingest', icon: Upload, primary: true },
    { label: 'Explore Knowledge Graph', tab: 'graph', icon: Network },
    { label: 'Ask a Question', tab: 'explore', icon: MessageSquare },
    { label: 'Compare Retrieval', tab: 'compare', icon: Scale },
  ];

  const renderDocStatus = (doc: DocumentMeta) => {
    const actualChunks = doc.actual_chunk_count ?? doc.chunk_count;
    const vectorOk = doc.vector_indexed ?? (status ? status.vector_store.faiss_chunk_vectors > 0 && actualChunks > 0 : false);
    if (doc.chunk_count === 0) {
      return (
        <span className="inline-flex items-center gap-1 rounded bg-amber-50 px-2 py-0.5 text-[11px] font-medium text-amber-700">
          Pending
        </span>
      );
    }
    if (!status) {
      return (
        <span className="inline-flex items-center gap-1 rounded bg-slate-100 px-2 py-0.5 text-[11px] font-medium text-[#64748B]">
          Unavailable
        </span>
      );
    }
    if (!vectorOk) {
      return (
        <span
          title="Document recorded in metadata, but chunk vectors are missing in FAISS"
          className="inline-flex items-center gap-1 rounded bg-rose-50 px-2 py-0.5 text-[11px] font-medium text-rose-700"
        >
          Failed
        </span>
      );
    }
    if (doc.graph_status === 'failed') {
      return (
        <span
          title={doc.graph_error || 'Graph extraction/indexing failed'}
          className="inline-flex items-center gap-1 rounded bg-rose-50 px-2 py-0.5 text-[11px] font-medium text-rose-700"
        >
          Graph Failed
        </span>
      );
    }
    if (doc.graph_status === 'fallback' || doc.graph_status === 'partial') {
      return (
        <span
          title={doc.graph_error || 'Graph extraction fell back to heuristics'}
          className="inline-flex items-center gap-1 rounded bg-amber-50 px-2 py-0.5 text-[11px] font-medium text-amber-700"
        >
          Vectors OK
        </span>
      );
    }
    return (
      <span className="inline-flex items-center gap-1 rounded bg-emerald-50 px-2 py-0.5 text-[11px] font-medium text-emerald-700">
        Indexed
      </span>
    );
  };

  return (
    <div className="mx-auto max-w-7xl space-y-5">
      {/* Top Heading */}
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold tracking-tight text-[#172B4D]">
            KnowledgeMesh Dashboard
          </h1>
          <p className="mt-0.5 text-sm text-[#64748B]">Technical Knowledge Intelligence</p>
        </div>

        <div className="flex items-center gap-2 text-xs text-[#64748B]">
          <span
            className={`inline-flex items-center gap-1.5 rounded border px-2.5 py-1 font-medium ${
              status
                ? 'border-emerald-200 bg-emerald-50 text-emerald-700'
                : 'border-[#E2E8F0] bg-white text-[#64748B]'
            }`}
          >
            <span className={`h-1.5 w-1.5 rounded-full ${status ? 'bg-emerald-600' : 'bg-slate-400'}`} />
            {loading && !status ? 'Checking API...' : status ? 'Backend Operational' : 'Backend Unavailable'}
          </span>
        </div>
      </div>

      {/* Four Real-Data Metric Cards */}
      <section className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4" aria-label="System Metrics">
        {metrics.map((m) => {
          const Icon = m.icon;
          return (
            <div key={m.label} className="km-card flex items-start justify-between p-4">
              <div>
                <div className="text-xs font-medium text-[#64748B]">{m.label}</div>
                <div className="mt-1.5 text-2xl font-semibold tabular-nums text-[#172B4D]">
                  {m.value !== null ? m.value.toLocaleString() : 'Unavailable'}
                </div>
                {m.note && <div className="mt-1 text-[11px] text-[#64748B]">{m.note}</div>}
              </div>
              <div className="flex h-8 w-8 items-center justify-center rounded-md border border-[#E2E8F0] bg-[#F5F7FA] text-[#172B4D]">
                <Icon className="h-4 w-4" />
              </div>
            </div>
          );
        })}
      </section>

      {/* Main Two-Column Section */}
      <section className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        {/* Left: Recent Documents Table */}
        <div className="km-card flex flex-col lg:col-span-7">
          <div className="flex items-center justify-between border-b border-[#E2E8F0] px-4 py-3">
            <h2 className="text-sm font-semibold text-[#172B4D]">Recent Documents</h2>
            <button
              type="button"
              onClick={() => onNavigate('ingest')}
              className="inline-flex items-center gap-1 text-xs font-medium text-[#2563EB] hover:underline"
            >
              Manage <ArrowUpRight className="h-3.5 w-3.5" />
            </button>
          </div>

          <div className="flex-1 overflow-x-auto">
            <table className="w-full border-collapse text-left text-xs">
              <thead>
                <tr className="border-b border-[#E2E8F0] bg-[#F8FAFC] text-[11px] font-semibold uppercase tracking-wider text-[#64748B]">
                  <th className="px-4 py-2.5">Document</th>
                  <th className="px-4 py-2.5">File Type</th>
                  <th className="px-4 py-2.5 text-right">Chunks</th>
                  <th className="px-4 py-2.5">Status</th>
                  <th className="px-4 py-2.5 text-right">Date</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#E2E8F0]">
                {recentDocs.length === 0 ? (
                  <tr>
                    <td colSpan={5} className="px-4 py-10 text-center text-xs text-[#64748B]">
                      <div>No documents indexed yet.</div>
                      <button
                        type="button"
                        onClick={() => onNavigate('ingest')}
                        className="mt-2.5 inline-flex items-center gap-1.5 rounded-md bg-[#2563EB] px-3 py-1.5 text-xs font-medium text-white hover:bg-[#1D4ED8]"
                      >
                        <Upload className="h-3.5 w-3.5" /> Upload Documents
                      </button>
                    </td>
                  </tr>
                ) : (
                  recentDocs.map((doc) => (
                    <tr key={doc.doc_id} className="hover:bg-[#F8FAFC]">
                      <td className="max-w-[230px] px-4 py-2.5 font-medium text-[#172B4D]">
                        <div className="flex items-center gap-1.5">
                          <span className="truncate">{doc.title}</span>
                          {doc.source_type === 'demo' && (
                            <span className="shrink-0 rounded bg-amber-50 px-1.5 py-0.5 text-[9px] font-semibold uppercase text-amber-700">
                              Demo
                            </span>
                          )}
                        </div>
                      </td>
                      <td className="px-4 py-2.5">
                        <span className="rounded border border-[#E2E8F0] bg-[#F5F7FA] px-1.5 py-0.5 font-mono text-[10px] font-medium text-[#172B4D]">
                          {doc.source_type.toUpperCase()}
                        </span>
                      </td>
                      <td className="px-4 py-2.5 text-right font-mono tabular-nums text-[#172B4D]">
                        {doc.chunk_count}
                      </td>
                      <td className="px-4 py-2.5">{renderDocStatus(doc)}</td>
                      <td className="whitespace-nowrap px-4 py-2.5 text-right text-[#64748B]">
                        {formatDate(doc.created_at)}
                      </td>
                    </tr>
                  ))
                )}
              </tbody>
            </table>
          </div>
        </div>

        {/* Right: Knowledge Graph Preview + Quick Actions */}
        <div className="flex flex-col gap-5 lg:col-span-5">
          <div className="km-card flex flex-col">
            <div className="flex items-center justify-between border-b border-[#E2E8F0] px-4 py-3">
              <div className="flex items-center gap-2">
                <h2 className="text-sm font-semibold text-[#172B4D]">Knowledge Graph Preview</h2>
                <span className="font-mono text-[11px] text-[#64748B]">
                  {totalEntities !== null ? `${totalEntities}N · ${totalRelations ?? 0}E` : 'Unavailable'}
                </span>
              </div>
              <button
                type="button"
                onClick={() => onNavigate('graph')}
                className="inline-flex items-center gap-1 text-xs font-medium text-[#2563EB] hover:underline"
              >
                Open Graph <ArrowUpRight className="h-3.5 w-3.5" />
              </button>
            </div>

            <div className="p-3">
              {previewGraph.nodes.length === 0 ? (
                <div className="flex h-44 flex-col items-center justify-center rounded border border-dashed border-[#E2E8F0] bg-[#F8FAFC] text-center">
                  <Network className="h-6 w-6 text-[#94A3B8]" />
                  <span className="mt-1.5 text-xs text-[#64748B]">No graph entities available.</span>
                </div>
              ) : (
                <div className="overflow-hidden rounded border border-[#E2E8F0] bg-[#F8FAFC]">
                  <svg viewBox="0 0 360 180" className="h-44 w-full">
                    {previewGraph.edges.map((edge) => (
                      <line
                        key={edge.id}
                        x1={edge.source.x}
                        y1={edge.source.y}
                        x2={edge.target.x}
                        y2={edge.target.y}
                        stroke="#CBD5E1"
                        strokeWidth={1.2}
                      />
                    ))}
                    {previewGraph.nodes.map((node, idx) => (
                      <g key={node.id}>
                        <circle
                          cx={node.x}
                          cy={node.y}
                          r={idx === 0 ? 7 : 5}
                          fill={idx === 0 ? '#2563EB' : '#172B4D'}
                          stroke="#FFFFFF"
                          strokeWidth={1.5}
                        />
                        {idx < 7 && (
                          <text
                            x={node.x}
                            y={node.y + 15}
                            textAnchor="middle"
                            fontSize="8.5"
                            fontWeight="500"
                            fill="#172B4D"
                          >
                            {node.name.length > 16 ? `${node.name.slice(0, 15)}…` : node.name}
                          </text>
                        )}
                      </g>
                    ))}
                  </svg>
                </div>
              )}
            </div>
          </div>

          <div className="km-card">
            <div className="border-b border-[#E2E8F0] px-4 py-3">
              <h2 className="text-sm font-semibold text-[#172B4D]">Quick Actions</h2>
            </div>
            <div className="grid grid-cols-1 gap-2.5 p-4 sm:grid-cols-2">
              {quickActions.map((action) => {
                const Icon = action.icon;
                return (
                  <button
                    key={action.tab}
                    type="button"
                    onClick={() => onNavigate(action.tab)}
                    className={`flex items-center gap-2 rounded-md px-3 py-2 text-left text-xs font-medium transition ${
                      action.primary
                        ? 'bg-[#2563EB] text-white hover:bg-[#1D4ED8]'
                        : 'border border-[#E2E8F0] bg-white text-[#172B4D] hover:bg-[#F8FAFC]'
                    }`}
                  >
                    <Icon className={`h-4 w-4 shrink-0 ${action.primary ? 'text-white' : 'text-[#2563EB]'}`} />
                    <span className="truncate">{action.label}</span>
                  </button>
                );
              })}
            </div>
          </div>
        </div>
      </section>

      {/* Bottom Two-Column Section: Recent Activity & System Status */}
      <section className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        <div className="km-card">
          <div className="border-b border-[#E2E8F0] px-4 py-3">
            <h2 className="text-sm font-semibold text-[#172B4D]">Recent Activity</h2>
          </div>
          <div className="divide-y divide-[#E2E8F0]">
            {activityItems.length === 0 ? (
              <div className="px-4 py-8 text-center text-xs text-[#64748B]">
                No recent ingestion or query activity.
              </div>
            ) : (
              activityItems.map((item) => (
                <div key={item.id} className="flex items-center justify-between gap-3 px-4 py-2.5">
                  <div className="min-w-0">
                    <div className="truncate text-xs font-medium text-[#172B4D]">{item.title}</div>
                    <div className="mt-0.5 truncate text-[11px] text-[#64748B]">{item.detail}</div>
                  </div>
                  <div className="flex shrink-0 items-center gap-2">
                    <span className="text-[11px] text-[#64748B]">{formatDateTime(item.timestamp)}</span>
                    <span
                      className={`rounded px-2 py-0.5 text-[10px] font-medium ${
                        item.status === 'indexed'
                          ? 'bg-emerald-50 text-emerald-700'
                          : item.status === 'error'
                            ? 'bg-rose-50 text-rose-700'
                            : 'bg-slate-100 text-[#172B4D]'
                      }`}
                    >
                      {item.status === 'indexed'
                        ? 'Indexed'
                        : item.status === 'error'
                          ? 'Partial'
                          : 'Recorded'}
                    </span>
                  </div>
                </div>
              ))
            )}
          </div>
        </div>

        <div className="km-card">
          <div className="flex items-center justify-between border-b border-[#E2E8F0] px-4 py-3">
            <h2 className="text-sm font-semibold text-[#172B4D]">System Status</h2>
            <button
              type="button"
              onClick={() => onNavigate('architecture')}
              className="inline-flex items-center gap-1 text-xs font-medium text-[#2563EB] hover:underline"
            >
              Details <ArrowUpRight className="h-3.5 w-3.5" />
            </button>
          </div>

          <div className="divide-y divide-[#E2E8F0] text-xs">
            <div className="flex items-center justify-between px-4 py-2.5">
              <div className="flex items-center gap-2 text-[#64748B]">
                <Database className="h-3.5 w-3.5" />
                <span>Neo4j Database</span>
              </div>
              {!status ? (
                <span className="rounded bg-slate-100 px-2 py-0.5 text-[11px] font-medium text-[#64748B]">
                  Unavailable
                </span>
              ) : (
                <div className="flex items-center gap-2">
                  <span className="font-mono text-[11px] text-[#64748B]">{status.neo4j.uri}</span>
                  <span
                    className={`inline-flex items-center gap-1 rounded px-2 py-0.5 text-[11px] font-medium ${
                      neo4jConnected ? 'bg-emerald-50 text-emerald-700' : 'bg-amber-50 text-amber-700'
                    }`}
                  >
                    {neo4jConnected ? <CheckCircle2 className="h-3 w-3" /> : <Clock className="h-3 w-3" />}
                    {neo4jConnected ? 'Connected' : 'Local Mirror'}
                  </span>
                </div>
              )}
            </div>

            <div className="flex items-center justify-between px-4 py-2.5">
              <div className="flex items-center gap-2 text-[#64748B]">
                <Layers className="h-3.5 w-3.5" />
                <span>FAISS Vector Index</span>
              </div>
              {!status ? (
                <span className="text-[11px] text-[#64748B]">Unavailable</span>
              ) : (
                <span className="font-mono text-[11px] text-[#172B4D]">
                  {status.vector_store.faiss_chunk_vectors > 0 || status.vector_store.faiss_entity_vectors > 0
                    ? `Initialized (${status.vector_store.faiss_chunk_vectors} chunks · ${status.vector_store.faiss_entity_vectors} entities)`
                    : 'Initialized (0 vectors)'}
                </span>
              )}
            </div>

            <div className="flex items-center justify-between px-4 py-2.5">
              <div className="flex items-center gap-2 text-[#64748B]">
                <Layers className="h-3.5 w-3.5" />
                <span>Embedding Model</span>
              </div>
              <span className="font-mono text-[11px] text-[#172B4D]">
                {status
                  ? `${status.vector_store.embedding_model} (${status.vector_store.embedding_dimension}d · ${status.vector_store.embedding_provider})`
                  : 'Unavailable'}
              </span>
            </div>

            <div className="flex items-center justify-between px-4 py-2.5">
              <div className="flex items-center gap-2 text-[#64748B]">
                <GitFork className="h-3.5 w-3.5" />
                <span>LLM Gateway (OpenRouter)</span>
              </div>
              {!status ? (
                <span className="text-[11px] text-[#64748B]">Unavailable</span>
              ) : (
                <div className="flex items-center gap-2">
                  <span className="max-w-[180px] truncate font-mono text-[11px] text-[#172B4D]">
                    {status.llm.active_model}
                  </span>
                  <span
                    className={`rounded px-2 py-0.5 text-[11px] font-medium ${
                      keyConfigured && !keyError
                        ? 'bg-emerald-50 text-emerald-700'
                        : 'bg-rose-50 text-rose-700'
                    }`}
                  >
                    {keyError ? 'Disconnected' : keyConfigured ? 'Connected' : 'Not Configured'}
                  </span>
                </div>
              )}
            </div>
          </div>
        </div>
      </section>
    </div>
  );
};
