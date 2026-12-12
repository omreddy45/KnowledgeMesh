import React, { useEffect, useRef, useState } from 'react';
import ReactMarkdown from 'react-markdown';
import remarkGfm from 'remark-gfm';
import {
  ChevronDown,
  ChevronRight,
  FileText,
  GitBranch,
  Send,
} from 'lucide-react';
import { api } from '../api';
import type { ChatMessage, GraphSnapshot, SubgraphContext } from '../types';

interface Props {
  graph: GraphSnapshot | null;
  activeModel: string;
  draftPrompt?: string;
  onClearDraft?: () => void;
  onHighlightSubgraph: (subgraph: SubgraphContext | null) => void;
  onFocusNode: (nodeId: string) => void;
}

const MODE_OPTIONS = [
  { id: 'hybrid', label: 'KnowledgeMesh Hybrid' },
  { id: 'graph', label: 'Graph-Only (Neo4j)' },
  { id: 'vector', label: 'RAG-Only (FAISS+BM25)' },
];

export const ChatCopilot: React.FC<Props> = ({
  activeModel,
  draftPrompt,
  onClearDraft,
  onHighlightSubgraph,
  onFocusNode,
}) => {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState('');
  const [mode, setMode] = useState('hybrid');
  const [hops, setHops] = useState(2);
  const [isStreaming, setIsStreaming] = useState(false);
  const [expandedEvidence, setExpandedEvidence] = useState<Record<string, boolean>>({});
  const scrollRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (draftPrompt) {
      setInput(`Explain how ${draftPrompt} connects to the knowledge graph and cite supporting sources.`);
      onClearDraft?.();
    }
  }, [draftPrompt, onClearDraft]);

  useEffect(() => {
    scrollRef.current?.scrollTo({ top: scrollRef.current.scrollHeight, behavior: 'smooth' });
  }, [messages]);

  const handleSend = async (customText?: string) => {
    const q = (customText ?? input).trim();
    if (!q || isStreaming) return;
    if (!customText) setInput('');

    const userMsg: ChatMessage = {
      id: `u_${Date.now()}`,
      role: 'user',
      content: q,
    };
    const assistantId = `a_${Date.now() + 1}`;
    const assistantMsg: ChatMessage = {
      id: assistantId,
      role: 'assistant',
      content: '',
      mode,
      streaming: true,
      steps: [],
    };

    const history = messages
      .filter((m) => !m.streaming && m.content)
      .slice(-4)
      .map((m) => ({ role: m.role, content: m.content }));

    setMessages((prev) => [...prev, userMsg, assistantMsg]);
    setIsStreaming(true);

    try {
      await api.streamQuery(
        {
          question: q,
          mode,
          graph_hops: hops,
          top_k_chunks: 6,
          model: activeModel || undefined,
          history,
        },
        {
          onStep: (ev) => {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantId
                  ? {
                      ...m,
                      steps: [...(m.steps || []).filter((s) => s.stage !== ev.stage), ev],
                    }
                  : m,
              ),
            );
          },
          onContext: (ev) => {
            onHighlightSubgraph(ev.subgraph);
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantId
                  ? {
                      ...m,
                      retrieval_ms: ev.retrieval_ms,
                      chunks: ev.chunks,
                      subgraph: ev.subgraph,
                    }
                  : m,
              ),
            );
          },
          onModel: (model) => {
            setMessages((prev) =>
              prev.map((m) => (m.id === assistantId ? { ...m, model } : m)),
            );
          },
          onToken: (text) => {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantId ? { ...m, content: m.content + text } : m,
              ),
            );
          },
          onDone: (ev) => {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantId
                  ? {
                      ...m,
                      streaming: false,
                      model: ev.model,
                      llm_ms: ev.llm_ms,
                      retrieval_ms: ev.retrieval_ms,
                    }
                  : m,
              ),
            );
          },
          onError: (msg) => {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantId
                  ? {
                      ...m,
                      streaming: false,
                      content: m.content ? `${m.content}\n\n**Error:** ${msg}` : `**Error:** ${msg}`,
                    }
                  : m,
              ),
            );
          },
        },
      );
    } catch (err) {
      setMessages((prev) =>
        prev.map((m) =>
          m.id === assistantId
            ? {
                ...m,
                streaming: false,
                content: `**Request failed:** ${err instanceof Error ? err.message : String(err)}`,
              }
            : m,
        ),
      );
    } finally {
      setIsStreaming(false);
    }
  };

  return (
    <div className="km-card flex h-full flex-col overflow-hidden">
      {/* Header & Retrieval Mode Controls */}
      <div className="border-b border-[#E2E8F0] bg-white px-4 py-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-sm font-semibold text-[#172B4D]">Question Answering</h2>
            <div className="font-mono text-[11px] text-[#64748B]">{activeModel || 'Loading model...'}</div>
          </div>

          <div className="flex items-center gap-1.5">
            <span className="text-[11px] font-medium text-[#64748B]">Depth:</span>
            {[1, 2, 3].map((h) => (
              <button
                key={h}
                type="button"
                onClick={() => setHops(h)}
                className={`rounded px-2 py-0.5 font-mono text-[11px] font-medium transition ${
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

        <div className="mt-2.5 flex flex-wrap gap-1.5">
          {MODE_OPTIONS.map((opt) => (
            <button
              key={opt.id}
              type="button"
              onClick={() => setMode(opt.id)}
              className={`rounded px-2.5 py-1 text-xs font-medium transition ${
                mode === opt.id
                  ? 'bg-[#172B4D] text-white'
                  : 'border border-[#E2E8F0] bg-[#F8FAFC] text-[#64748B] hover:text-[#172B4D]'
              }`}
            >
              {opt.label}
            </button>
          ))}
        </div>
      </div>

      {/* Messages Feed */}
      <div ref={scrollRef} className="flex-1 space-y-4 overflow-y-auto bg-[#F8FAFC] p-4">
        {messages.length === 0 && (
          <div className="flex h-full items-center justify-center text-center">
            <div className="max-w-xs text-xs text-[#64748B]">
              Enter a technical question below to retrieve document chunks and graph relationships.
            </div>
          </div>
        )}

        {messages.map((m) => (
          <div key={m.id} className={m.role === 'user' ? 'flex justify-end' : 'space-y-2'}>
            {m.role === 'user' ? (
              <div className="max-w-[85%] rounded-lg bg-[#2563EB] px-3.5 py-2 text-xs text-white">
                {m.content}
              </div>
            ) : (
              <div className="rounded-lg border border-[#E2E8F0] bg-white p-3.5">
                {/* Pipeline Steps */}
                {m.steps && m.steps.length > 0 && (
                  <div className="mb-2.5 flex flex-wrap items-center gap-1.5">
                    {m.steps.map((st, idx) => (
                      <span
                        key={idx}
                        className={`rounded border px-2 py-0.5 font-mono text-[10px] ${
                          st.status === 'error'
                            ? 'border-rose-200 bg-rose-50 text-rose-700'
                            : 'border-[#E2E8F0] bg-[#F8FAFC] text-[#475569]'
                        }`}
                      >
                        {st.label}
                      </span>
                    ))}
                  </div>
                )}

                {/* Answer Markdown */}
                <div className="prose prose-slate max-w-none text-xs leading-relaxed text-[#172B4D] prose-headings:text-sm prose-headings:font-semibold prose-headings:text-[#172B4D] prose-strong:text-[#172B4D] prose-code:text-[#2563EB]">
                  {m.content ? (
                    <ReactMarkdown remarkPlugins={[remarkGfm]}>{m.content}</ReactMarkdown>
                  ) : (
                    <span className="text-xs text-[#64748B]">Retrieving context and generating answer...</span>
                  )}
                </div>

                {/* Citations & Context */}
                {!m.streaming && (m.chunks?.length || m.subgraph?.nodes.length) ? (
                  <div className="mt-3 border-t border-[#E2E8F0] pt-2.5">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex flex-wrap items-center gap-2 font-mono text-[10px] text-[#64748B]">
                        {m.retrieval_ms !== undefined && <span>Retrieval: {m.retrieval_ms}ms</span>}
                        {m.llm_ms !== undefined && <span>LLM: {m.llm_ms}ms</span>}
                        {m.model && <span>{m.model}</span>}
                      </div>
                      <button
                        type="button"
                        onClick={() =>
                          setExpandedEvidence((prev) => ({ ...prev, [m.id]: !prev[m.id] }))
                        }
                        className="inline-flex items-center gap-1 rounded border border-[#E2E8F0] bg-[#F8FAFC] px-2 py-1 text-[11px] font-medium text-[#2563EB] hover:bg-[#EFF6FF]"
                      >
                        {expandedEvidence[m.id] ? (
                          <ChevronDown className="h-3.5 w-3.5" />
                        ) : (
                          <ChevronRight className="h-3.5 w-3.5" />
                        )}
                        Sources ({m.chunks?.length || 0} chunks · {m.subgraph?.nodes.length || 0} nodes)
                      </button>
                    </div>

                    {/* Entity Chips */}
                    {m.subgraph && m.subgraph.nodes.length > 0 && (
                      <div className="mt-2 flex flex-wrap gap-1">
                        {m.subgraph.nodes.slice(0, 10).map((node) => (
                          <button
                            key={node.id}
                            type="button"
                            onClick={() => {
                              onHighlightSubgraph(m.subgraph!);
                              onFocusNode(node.id);
                            }}
                            className="rounded border border-[#BFDBFE] bg-[#EFF6FF] px-1.5 py-0.5 text-[10px] font-medium text-[#1D4ED8] hover:bg-[#DBEAFE]"
                          >
                            {node.name}
                          </button>
                        ))}
                      </div>
                    )}

                    {/* Expanded Chunks & Bridge Paths */}
                    {expandedEvidence[m.id] && (
                      <div className="mt-3 space-y-2">
                        {m.subgraph && m.subgraph.paths.length > 0 && (
                          <div className="rounded border border-emerald-200 bg-emerald-50 p-2.5">
                            <div className="mb-1 flex items-center gap-1.5 text-[10px] font-semibold uppercase tracking-wider text-emerald-800">
                              <GitBranch className="h-3 w-3" /> Bridge Paths
                            </div>
                            <div className="space-y-1 font-mono text-[11px] text-emerald-900">
                              {m.subgraph.paths.map((p, idx) => (
                                <div key={idx}>{p.join(' -> ')}</div>
                              ))}
                            </div>
                          </div>
                        )}

                        {m.chunks?.map((ch) => (
                          <div
                            key={ch.chunk_id}
                            className="rounded border border-[#E2E8F0] bg-[#F8FAFC] p-2.5"
                          >
                            <div className="flex flex-wrap items-center justify-between gap-2">
                              <span className="inline-flex items-center gap-1 text-[11px] font-semibold text-[#172B4D]">
                                <FileText className="h-3 w-3 text-[#2563EB]" /> {ch.citation} · {ch.doc_title}
                              </span>
                              <span className="font-mono text-[10px] text-[#64748B]">
                                RRF {ch.rrf_score} | Vec {ch.dense_score} | BM25 {ch.bm25_score}
                              </span>
                            </div>
                            <p className="mt-1 text-[11px] leading-relaxed text-[#475569]">{ch.text}</p>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                ) : null}
              </div>
            )}
          </div>
        ))}
      </div>

      {/* Input Composer */}
      <div className="border-t border-[#E2E8F0] bg-white p-3">
        <form
          onSubmit={(e) => {
            e.preventDefault();
            handleSend();
          }}
          className="flex items-center gap-2"
        >
          <input
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder="Ask a technical question..."
            disabled={isStreaming}
            className="flex-1 rounded-md border border-[#E2E8F0] bg-white px-3 py-2 text-xs text-[#172B4D] placeholder-[#94A3B8] outline-none focus:border-[#2563EB]"
          />
          <button
            type="submit"
            disabled={isStreaming || !input.trim()}
            className="inline-flex items-center gap-1.5 rounded-md bg-[#2563EB] px-3.5 py-2 text-xs font-medium text-white transition hover:bg-[#1D4ED8] disabled:opacity-40"
          >
            <Send className="h-3.5 w-3.5" />
            Ask
          </button>
        </form>
      </div>
    </div>
  );
};
