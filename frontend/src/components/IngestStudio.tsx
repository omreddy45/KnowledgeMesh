import React, { useMemo, useRef, useState } from 'react';
import {
  AlertCircle,
  CheckCircle2,
  Database,
  FileText,
  Globe,
  Loader2,
  Trash2,
  UploadCloud,
} from 'lucide-react';
import { api } from '../api';
import type { DemoPreset, DocumentMeta, SystemStatus } from '../types';

interface Props {
  documents: DocumentMeta[];
  presets: DemoPreset[];
  status: SystemStatus | null;
  onRefresh: () => Promise<void>;
}

type ProcessingState = 'idle' | 'processing' | 'indexed' | 'partial' | 'failed';

export const IngestStudio: React.FC<Props> = ({ documents, presets, status, onRefresh }) => {
  const [tab, setTab] = useState<'file' | 'text' | 'url' | 'presets'>('file');
  const [title, setTitle] = useState('');
  const [text, setText] = useState('');
  const [url, setUrl] = useState('');
  const [chunkSize, setChunkSize] = useState(650);
  const [extractWithLlm, setExtractWithLlm] = useState(true);
  const [busy, setBusy] = useState<string | null>(null);
  const [procState, setProcState] = useState<ProcessingState>('idle');
  const [statusMsg, setStatusMsg] = useState<string | null>(null);
  const [confirmClearDemo, setConfirmClearDemo] = useState(false);
  const [confirmResetAll, setConfirmResetAll] = useState(false);
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const userDocs = useMemo(
    () => documents.filter((d) => d.source_type !== 'demo'),
    [documents],
  );
  const demoDocs = useMemo(
    () => documents.filter((d) => d.source_type === 'demo'),
    [documents],
  );

  const faissChunksCount = status?.vector_store.faiss_chunk_vectors ?? 0;

  const runAction = async (label: string, fn: () => Promise<void>) => {
    setBusy(label);
    setProcState('processing');
    setStatusMsg(null);
    try {
      await fn();
      await onRefresh();
    } catch (err) {
      setProcState('failed');
      setStatusMsg(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(null);
    }
  };

  const handleFiles = (files: FileList | null) => {
    if (!files || files.length === 0) return;
    const file = files[0];
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
    runAction('file', async () => {
      const res = await api.ingestFile(file, chunkSize, 100, extractWithLlm);
      const doc = res.document;
      const hasGraphWarn =
        doc.graph_status === 'fallback' || doc.graph_status === 'partial' || doc.graph_status === 'failed';
      setProcState(hasGraphWarn ? 'partial' : 'indexed');
      setStatusMsg(
        hasGraphWarn
          ? `Vectors indexed (${doc.chunk_count} chunks in FAISS). Graph extraction used fallback (${doc.graph_error || doc.extractor_model}).`
          : `Indexed "${doc.title}" (${doc.chunk_count} chunks, ${doc.entity_count} entities).`,
      );
    });
  };

  const handleIngestText = (e: React.FormEvent) => {
    e.preventDefault();
    if (!title.trim() || !text.trim()) return;
    runAction('text', async () => {
      const res = await api.ingestText({
        title: title.trim(),
        text: text.trim(),
        chunk_size: chunkSize,
        chunk_overlap: 100,
        extract_with_llm: extractWithLlm,
      });
      const doc = res.document;
      const hasGraphWarn =
        doc.graph_status === 'fallback' || doc.graph_status === 'partial' || doc.graph_status === 'failed';
      setTitle('');
      setText('');
      setProcState(hasGraphWarn ? 'partial' : 'indexed');
      setStatusMsg(
        hasGraphWarn
          ? `Vectors indexed (${doc.chunk_count} chunks in FAISS). Graph extraction used fallback (${doc.graph_error || doc.extractor_model}).`
          : `Indexed "${doc.title}" (${doc.chunk_count} chunks, ${doc.entity_count} entities).`,
      );
    });
  };

  const handleIngestUrl = (e: React.FormEvent) => {
    e.preventDefault();
    if (!url.trim()) return;
    runAction('url', async () => {
      const res = await api.ingestUrl({
        url: url.trim(),
        chunk_size: chunkSize,
        chunk_overlap: 100,
        extract_with_llm: extractWithLlm,
      });
      const doc = res.document;
      const hasGraphWarn =
        doc.graph_status === 'fallback' || doc.graph_status === 'partial' || doc.graph_status === 'failed';
      setUrl('');
      setProcState(hasGraphWarn ? 'partial' : 'indexed');
      setStatusMsg(
        hasGraphWarn
          ? `Vectors indexed (${doc.chunk_count} chunks in FAISS). Graph extraction used fallback (${doc.graph_error || doc.extractor_model}).`
          : `Indexed "${doc.title}" (${doc.chunk_count} chunks, ${doc.entity_count} entities).`,
      );
    });
  };

  const handleLoadPreset = (presetId: string) =>
    runAction(`preset:${presetId}`, async () => {
      const res = await api.loadDemoPreset(presetId, false);
      setProcState('indexed');
      setStatusMsg(`Loaded ${res.documents.length} demo documents.`);
    });

  const handleClearDemoData = () =>
    runAction('clear-demo', async () => {
      for (const d of demoDocs) {
        await api.deleteDocument(d.doc_id);
      }
      setConfirmClearDemo(false);
      setProcState('indexed');
      setStatusMsg(`Removed ${demoDocs.length} demo document(s). User documents preserved.`);
    });

  const renderDocStatus = (doc: DocumentMeta) => {
    const actualChunks = doc.actual_chunk_count ?? doc.chunk_count;
    const vectorOk = doc.vector_indexed ?? (actualChunks > 0 && faissChunksCount > 0);
    if (doc.chunk_count === 0) {
      return (
        <span className="inline-flex items-center gap-1 rounded bg-amber-50 px-2 py-0.5 text-[11px] font-medium text-amber-700">
          Pending
        </span>
      );
    }
    if (!vectorOk) {
      return (
        <span
          title="Metadata recorded, but chunk vectors are missing in FAISS"
          className="inline-flex items-center gap-1 rounded bg-rose-50 px-2 py-0.5 text-[11px] font-medium text-rose-700"
        >
          Failed (No Vectors)
        </span>
      );
    }
    if (doc.graph_status === 'failed') {
      return (
        <span
          title={doc.graph_error || 'Graph extraction/indexing failed'}
          className="inline-flex items-center gap-1 rounded bg-rose-50 px-2 py-0.5 text-[11px] font-medium text-rose-700"
        >
          Vectors OK · Graph Failed
        </span>
      );
    }
    if (doc.graph_status === 'fallback' || doc.graph_status === 'partial') {
      return (
        <span
          title={doc.graph_error || 'Graph extraction fell back to heuristics'}
          className="inline-flex items-center gap-1 rounded bg-amber-50 px-2 py-0.5 text-[11px] font-medium text-amber-700"
        >
          Vectors OK · Graph Fallback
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
      {/* Page Heading */}
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold tracking-tight text-[#172B4D]">Ingest Studio</h1>
          <p className="mt-0.5 text-sm text-[#64748B]">
            Document upload, URL ingestion, and corpus management
          </p>
        </div>

        {/* Processing Status Indicator */}
        <div className="flex items-center gap-2 text-xs">
          <span className="text-[#64748B]">Status:</span>
          {procState === 'idle' && (
            <span className="rounded border border-[#E2E8F0] bg-white px-2.5 py-1 font-medium text-[#64748B]">
              Pending Input
            </span>
          )}
          {procState === 'processing' && (
            <span className="inline-flex items-center gap-1.5 rounded border border-blue-200 bg-blue-50 px-2.5 py-1 font-medium text-[#2563EB]">
              <Loader2 className="h-3.5 w-3.5 animate-spin" /> Processing
            </span>
          )}
          {procState === 'indexed' && (
            <span className="inline-flex items-center gap-1.5 rounded border border-emerald-200 bg-emerald-50 px-2.5 py-1 font-medium text-emerald-700">
              <CheckCircle2 className="h-3.5 w-3.5" /> Indexed
            </span>
          )}
          {procState === 'partial' && (
            <span className="inline-flex items-center gap-1.5 rounded border border-amber-200 bg-amber-50 px-2.5 py-1 font-medium text-amber-700">
              <AlertCircle className="h-3.5 w-3.5" /> Indexed (Graph Fallback)
            </span>
          )}
          {procState === 'failed' && (
            <span className="inline-flex items-center gap-1.5 rounded border border-rose-200 bg-rose-50 px-2.5 py-1 font-medium text-rose-700">
              <AlertCircle className="h-3.5 w-3.5" /> Failed
            </span>
          )}
        </div>
      </div>

      {/* Main Grid */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        {/* Left: Ingestion Controls */}
        <div className="km-card p-5 lg:col-span-5">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#E2E8F0] pb-3">
            <h2 className="text-sm font-semibold text-[#172B4D]">Add Knowledge Source</h2>
            <label className="flex cursor-pointer items-center gap-1.5 text-xs text-[#475569]">
              <input
                type="checkbox"
                checked={extractWithLlm}
                onChange={(e) => setExtractWithLlm(e.target.checked)}
                className="accent-[#2563EB]"
              />
              LLM Triple Extraction
            </label>
          </div>

          <div className="mt-3 flex flex-wrap gap-1.5">
            {[
              { id: 'file', label: 'Upload File', icon: UploadCloud },
              { id: 'text', label: 'Paste Text', icon: FileText },
              { id: 'url', label: 'Web URL', icon: Globe },
              { id: 'presets', label: 'Demo Datasets', icon: Database },
            ].map((item) => {
              const Icon = item.icon;
              const active = tab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setTab(item.id as typeof tab)}
                  className={`inline-flex items-center gap-1.5 rounded-md px-3 py-1.5 text-xs font-medium transition ${
                    active
                      ? 'bg-[#2563EB] text-white'
                      : 'border border-[#E2E8F0] bg-[#F8FAFC] text-[#475569] hover:text-[#172B4D]'
                  }`}
                >
                  <Icon className="h-3.5 w-3.5" />
                  {item.label}
                </button>
              );
            })}
          </div>

          {statusMsg && (
            <div
              className={`mt-3 rounded border px-3 py-2 text-xs ${
                procState === 'failed'
                  ? 'border-rose-200 bg-rose-50 text-rose-700'
                  : procState === 'partial'
                    ? 'border-amber-200 bg-amber-50 text-amber-800'
                    : 'border-emerald-200 bg-emerald-50 text-emerald-700'
              }`}
            >
              {statusMsg}
            </div>
          )}

          <div className="mt-4">
            {tab === 'file' && (
              <div
                onDragOver={(e) => e.preventDefault()}
                onDrop={(e) => {
                  e.preventDefault();
                  handleFiles(e.dataTransfer.files);
                }}
                onClick={() => fileInputRef.current?.click()}
                className="flex cursor-pointer flex-col items-center justify-center rounded-md border-2 border-dashed border-[#CBD5E1] bg-[#F8FAFC] p-8 text-center transition hover:border-[#2563EB] hover:bg-[#EFF6FF]/40"
              >
                <input
                  ref={fileInputRef}
                  type="file"
                  accept=".pdf,.docx,.txt,.md,.markdown,.html,.htm,.json,.csv"
                  onChange={(e) => handleFiles(e.target.files)}
                  className="hidden"
                />
                {busy === 'file' ? (
                  <Loader2 className="h-7 w-7 animate-spin text-[#2563EB]" />
                ) : (
                  <UploadCloud className="h-7 w-7 text-[#2563EB]" />
                )}
                <div className="mt-2.5 text-xs font-semibold text-[#172B4D]">
                  {busy === 'file' ? 'Processing file...' : 'Drop a file here or click to browse'}
                </div>
                <p className="mt-1 text-[11px] text-[#64748B]">
                  Supported: PDF, DOCX, MD, TXT, HTML, JSON, CSV
                </p>
              </div>
            )}

            {tab === 'text' && (
              <form onSubmit={handleIngestText} className="space-y-3">
                <input
                  value={title}
                  onChange={(e) => setTitle(e.target.value)}
                  placeholder="Document title"
                  className="w-full rounded-md border border-[#E2E8F0] bg-white px-3 py-2 text-xs text-[#172B4D] placeholder-[#94A3B8] outline-none focus:border-[#2563EB]"
                />
                <textarea
                  rows={6}
                  value={text}
                  onChange={(e) => setText(e.target.value)}
                  placeholder="Paste technical text..."
                  className="w-full rounded-md border border-[#E2E8F0] bg-white p-3 text-xs text-[#172B4D] placeholder-[#94A3B8] outline-none focus:border-[#2563EB]"
                />
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex items-center gap-2 text-xs text-[#64748B]">
                    <span>Chunk size:</span>
                    <input
                      type="range"
                      min={300}
                      max={1500}
                      step={50}
                      value={chunkSize}
                      onChange={(e) => setChunkSize(Number(e.target.value))}
                      className="accent-[#2563EB]"
                    />
                    <span className="font-mono text-[#172B4D]">{chunkSize}</span>
                  </div>
                  <button
                    type="submit"
                    disabled={Boolean(busy) || !title.trim() || !text.trim()}
                    className="inline-flex items-center gap-1.5 rounded-md bg-[#2563EB] px-3.5 py-2 text-xs font-medium text-white hover:bg-[#1D4ED8] disabled:opacity-40"
                  >
                    {busy === 'text' && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
                    Ingest Text
                  </button>
                </div>
              </form>
            )}

            {tab === 'url' && (
              <form onSubmit={handleIngestUrl} className="space-y-3">
                <input
                  value={url}
                  onChange={(e) => setUrl(e.target.value)}
                  placeholder="https://example.com/documentation"
                  className="w-full rounded-md border border-[#E2E8F0] bg-white px-3 py-2 text-xs text-[#172B4D] placeholder-[#94A3B8] outline-none focus:border-[#2563EB]"
                />
                <button
                  type="submit"
                  disabled={Boolean(busy) || !url.trim()}
                  className="inline-flex items-center gap-1.5 rounded-md bg-[#2563EB] px-3.5 py-2 text-xs font-medium text-white hover:bg-[#1D4ED8] disabled:opacity-40"
                >
                  {busy === 'url' && <Loader2 className="h-3.5 w-3.5 animate-spin" />}
                  Fetch &amp; Index URL
                </button>
              </form>
            )}

            {tab === 'presets' && (
              <div className="space-y-2.5">
                <div className="rounded border border-amber-200 bg-amber-50 px-3 py-2 text-[11px] text-amber-800">
                  Optional sample datasets for testing. Demo records are tracked separately from uploaded documents.
                </div>
                {presets.map((p) => (
                  <div
                    key={p.id}
                    className="flex items-center justify-between gap-3 rounded-md border border-[#E2E8F0] bg-[#F8FAFC] p-3"
                  >
                    <div className="min-w-0">
                      <div className="text-xs font-semibold text-[#172B4D]">{p.title}</div>
                      <p className="mt-0.5 text-[11px] text-[#64748B]">{p.description}</p>
                    </div>
                    <button
                      type="button"
                      disabled={Boolean(busy)}
                      onClick={() => handleLoadPreset(p.id)}
                      className="shrink-0 rounded-md bg-[#172B4D] px-3 py-1.5 text-xs font-medium text-white hover:bg-[#0F1E38] disabled:opacity-50"
                    >
                      {busy === `preset:${p.id}` ? 'Loading...' : `Load (${p.doc_count})`}
                    </button>
                  </div>
                ))}
              </div>
            )}
          </div>
        </div>

        {/* Right: User Documents & Demo Documents Tables */}
        <div className="space-y-5 lg:col-span-7">
          {/* User Uploaded Documents */}
          <div className="km-card">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#E2E8F0] px-4 py-3">
              <div className="flex items-center gap-2">
                <h2 className="text-sm font-semibold text-[#172B4D]">
                  Uploaded Documents ({userDocs.length})
                </h2>
              </div>

              {documents.length > 0 && (
                <div className="flex items-center gap-2">
                  {confirmResetAll ? (
                    <div className="flex items-center gap-1.5 text-[11px]">
                      <span className="text-rose-700">Clear entire workspace?</span>
                      <button
                        type="button"
                        onClick={() =>
                          runAction('reset', async () => {
                            await api.resetWorkspace();
                            setConfirmResetAll(false);
                            setProcState('idle');
                            setStatusMsg('Workspace cleared.');
                          })
                        }
                        className="rounded bg-rose-600 px-2 py-0.5 font-medium text-white hover:bg-rose-700"
                      >
                        Confirm
                      </button>
                      <button
                        type="button"
                        onClick={() => setConfirmResetAll(false)}
                        className="rounded border border-[#E2E8F0] px-2 py-0.5 text-[#64748B]"
                      >
                        Cancel
                      </button>
                    </div>
                  ) : (
                    <button
                      type="button"
                      onClick={() => setConfirmResetAll(true)}
                      className="rounded border border-rose-200 bg-rose-50 px-2.5 py-1 text-[11px] font-medium text-rose-700 hover:bg-rose-100"
                    >
                      Clear All
                    </button>
                  )}
                </div>
              )}
            </div>

            <div className="overflow-x-auto">
              <table className="w-full border-collapse text-left text-xs">
                <thead>
                  <tr className="border-b border-[#E2E8F0] bg-[#F8FAFC] text-[11px] font-semibold uppercase tracking-wider text-[#64748B]">
                    <th className="px-4 py-2.5">Name</th>
                    <th className="px-4 py-2.5">Type</th>
                    <th className="px-4 py-2.5 text-right">Chunks</th>
                    <th className="px-4 py-2.5 text-right">Entities</th>
                    <th className="px-4 py-2.5">Status</th>
                    <th className="px-4 py-2.5 text-right">Action</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#E2E8F0]">
                  {userDocs.length === 0 ? (
                    <tr>
                      <td colSpan={6} className="px-4 py-8 text-center text-xs text-[#64748B]">
                        No user documents uploaded yet.
                      </td>
                    </tr>
                  ) : (
                    userDocs.map((doc) => (
                      <tr key={doc.doc_id} className="hover:bg-[#F8FAFC]">
                        <td className="max-w-[200px] truncate px-4 py-2.5 font-medium text-[#172B4D]">
                          {doc.title}
                        </td>
                        <td className="px-4 py-2.5 font-mono text-[11px] text-[#64748B]">
                          {doc.source_type.toUpperCase()}
                        </td>
                        <td className="px-4 py-2.5 text-right font-mono">{doc.chunk_count}</td>
                        <td className="px-4 py-2.5 text-right font-mono">{doc.entity_count}</td>
                        <td className="px-4 py-2.5">{renderDocStatus(doc)}</td>
                        <td className="px-4 py-2.5 text-right">
                          {confirmDeleteId === doc.doc_id ? (
                            <span className="inline-flex items-center gap-1">
                              <button
                                type="button"
                                onClick={() =>
                                  runAction(`del:${doc.doc_id}`, async () => {
                                    await api.deleteDocument(doc.doc_id);
                                    setConfirmDeleteId(null);
                                    setProcState('indexed');
                                    setStatusMsg(`Deleted "${doc.title}".`);
                                  })
                                }
                                className="rounded bg-rose-600 px-2 py-0.5 text-[10px] font-medium text-white"
                              >
                                Delete
                              </button>
                              <button
                                type="button"
                                onClick={() => setConfirmDeleteId(null)}
                                className="rounded border border-[#E2E8F0] px-1.5 py-0.5 text-[10px] text-[#64748B]"
                              >
                                Cancel
                              </button>
                            </span>
                          ) : (
                            <button
                              type="button"
                              onClick={() => setConfirmDeleteId(doc.doc_id)}
                              title="Delete Document"
                              className="rounded p-1 text-[#64748B] hover:bg-rose-50 hover:text-rose-700"
                            >
                              <Trash2 className="h-3.5 w-3.5" />
                            </button>
                          )}
                        </td>
                      </tr>
                    ))
                  )}
                </tbody>
              </table>
            </div>
          </div>

          {/* Demo Dataset Records (Separated) */}
          <div className="km-card">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#E2E8F0] px-4 py-3">
              <div className="flex items-center gap-2">
                <h2 className="text-sm font-semibold text-[#172B4D]">
                  Demonstration Data ({demoDocs.length})
                </h2>
                <span className="rounded bg-amber-50 px-2 py-0.5 text-[10px] font-semibold uppercase text-amber-700">
                  Demo Only
                </span>
              </div>

              {demoDocs.length > 0 && (
                <div>
                  {confirmClearDemo ? (
                    <div className="flex items-center gap-1.5 text-[11px]">
                      <span className="text-[#172B4D]">Remove demo records?</span>
                      <button
                        type="button"
                        onClick={handleClearDemoData}
                        className="rounded bg-[#172B4D] px-2 py-0.5 font-medium text-white hover:bg-[#0F1E38]"
                      >
                        Confirm
                      </button>
                      <button
                        type="button"
                        onClick={() => setConfirmClearDemo(false)}
                        className="rounded border border-[#E2E8F0] px-2 py-0.5 text-[#64748B]"
                      >
                        Cancel
                      </button>
                    </div>
                  ) : (
                    <button
                      type="button"
                      onClick={() => setConfirmClearDemo(true)}
                      className="rounded border border-[#E2E8F0] bg-white px-2.5 py-1 text-[11px] font-medium text-[#172B4D] hover:bg-[#F8FAFC]"
                    >
                      Clear Demo Data
                    </button>
                  )}
                </div>
              )}
            </div>

            <div className="overflow-x-auto">
              <table className="w-full border-collapse text-left text-xs">
                <thead>
                  <tr className="border-b border-[#E2E8F0] bg-[#F8FAFC] text-[11px] font-semibold uppercase tracking-wider text-[#64748B]">
                    <th className="px-4 py-2">Sample Document</th>
                    <th className="px-4 py-2 text-right">Chunks</th>
                    <th className="px-4 py-2 text-right">Entities</th>
                    <th className="px-4 py-2">Status</th>
                    <th className="px-4 py-2 text-right">Action</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#E2E8F0]">
                  {demoDocs.length === 0 ? (
                    <tr>
                      <td colSpan={5} className="px-4 py-6 text-center text-xs text-[#64748B]">
                        No demonstration datasets loaded.
                      </td>
                    </tr>
                  ) : (
                    demoDocs.map((doc) => (
                      <tr key={doc.doc_id} className="hover:bg-[#F8FAFC]">
                        <td className="max-w-[220px] truncate px-4 py-2 font-medium text-[#172B4D]">
                          {doc.title}
                        </td>
                        <td className="px-4 py-2 text-right font-mono">{doc.chunk_count}</td>
                        <td className="px-4 py-2 text-right font-mono">{doc.entity_count}</td>
                        <td className="px-4 py-2">{renderDocStatus(doc)}</td>
                        <td className="px-4 py-2 text-right">
                          <button
                            type="button"
                            onClick={() =>
                              runAction(`del:${doc.doc_id}`, async () => {
                                await api.deleteDocument(doc.doc_id);
                                setProcState('indexed');
                                setStatusMsg(`Removed demo document "${doc.title}".`);
                              })
                            }
                            title="Remove Demo Document"
                            className="rounded p-1 text-[#64748B] hover:bg-rose-50 hover:text-rose-700"
                          >
                            <Trash2 className="h-3.5 w-3.5" />
                          </button>
                        </td>
                      </tr>
                    ))
                  )}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
