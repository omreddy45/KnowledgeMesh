import React, { useState } from 'react';
import { api } from '../api';
import type { SystemStatus } from '../types';

interface Props {
  status: SystemStatus | null;
  onRefresh: () => Promise<void>;
}

export const ArchitectureLab: React.FC<Props> = ({ status, onRefresh }) => {
  const [saving, setSaving] = useState(false);
  const [notice, setNotice] = useState<{ ok: boolean; msg: string } | null>(null);

  const handleSelectModel = async (modelId: string) => {
    setSaving(true);
    setNotice(null);
    try {
      await api.updateConfig({ openrouter_model: modelId });
      setNotice({ ok: true, msg: `Active LLM updated to ${modelId}.` });
      await onRefresh();
    } catch (err) {
      setNotice({ ok: false, msg: err instanceof Error ? err.message : String(err) });
    } finally {
      setSaving(false);
    }
  };

  const handleEmbeddingSwitch = async (provider: 'local' | 'openrouter') => {
    setSaving(true);
    setNotice(null);
    try {
      const res = await api.updateConfig({ embedding_provider: provider });
      setNotice({
        ok: !res.warning,
        msg: res.warning
          ? `Embedding provider switched to ${provider} (${res.warning})`
          : `Embedding provider switched to ${provider} and persisted.`,
      });
      await onRefresh();
    } catch (err) {
      setNotice({ ok: false, msg: err instanceof Error ? err.message : String(err) });
    } finally {
      setSaving(false);
    }
  };

  const keyData = status?.llm.openrouter_key || {};
  const keyConfigured = Boolean(keyData.configured);
  const keyError = keyData.error as string | undefined;
  const freeDaily = keyData.free_model_daily_requests as
    | { used?: number; limit?: number; remaining?: number }
    | undefined;

  const stackRows = [
    {
      component: 'OpenRouter Connection',
      value: !status
        ? 'Unavailable'
        : keyError
          ? `Error (${keyError})`
          : keyConfigured
            ? freeDaily?.remaining !== undefined
              ? `Connected (${freeDaily.remaining}/${freeDaily.limit ?? '—'} daily free remaining)`
              : 'Connected'
            : 'Not Configured',
      badge: !status ? 'neutral' : keyConfigured && !keyError ? 'ok' : 'warn',
    },
    {
      component: 'Active LLM Model',
      value: status?.llm.active_model || 'Unavailable',
      badge: status?.llm.active_model ? 'ok' : 'neutral',
    },
    {
      component: 'Embedding Model',
      value: status
        ? `${status.vector_store.embedding_model} (${status.vector_store.embedding_dimension}d · ${status.vector_store.embedding_provider})`
        : 'Unavailable',
      badge: status ? 'ok' : 'neutral',
    },
    {
      component: 'FAISS Index',
      value: status
        ? `IndexFlatIP (${status.vector_store.faiss_chunk_vectors} chunks · ${status.vector_store.faiss_entity_vectors} entities)`
        : 'Unavailable',
      badge: status ? 'ok' : 'neutral',
    },
    {
      component: 'Neo4j Connection',
      value: !status
        ? 'Unavailable'
        : status.neo4j.connected
          ? `Connected (${status.neo4j.uri})`
          : `Local Mirror (${status.graph_stats.nodes} nodes · ${status.graph_stats.edges} edges)`,
      badge: !status ? 'neutral' : status.neo4j.connected ? 'ok' : 'warn',
    },
  ];

  return (
    <div className="mx-auto max-w-6xl space-y-5">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold tracking-tight text-[#172B4D]">LLM &amp; Stack</h1>
          <p className="mt-0.5 text-sm text-[#64748B]">
            Active model configuration and runtime service status
          </p>
        </div>

        {status && (
          <button
            type="button"
            disabled={saving}
            onClick={() =>
              handleEmbeddingSwitch(
                status.vector_store.embedding_provider === 'local' ? 'openrouter' : 'local',
              )
            }
            className="rounded-md border border-[#E2E8F0] bg-white px-3 py-1.5 text-xs font-medium text-[#172B4D] hover:bg-[#F8FAFC] disabled:opacity-50"
          >
            Switch Embeddings to{' '}
            {status.vector_store.embedding_provider === 'local' ? 'OpenRouter API' : 'Local FastEmbed'}
          </button>
        )}
      </div>

      {notice && (
        <div
          className={`rounded border px-3.5 py-2 text-xs ${
            notice.ok
              ? 'border-emerald-200 bg-emerald-50 text-emerald-700'
              : 'border-rose-200 bg-rose-50 text-rose-700'
          }`}
        >
          {notice.msg}
        </div>
      )}

      {/* Runtime Stack Status Table */}
      <div className="km-card overflow-hidden">
        <div className="border-b border-[#E2E8F0] px-4 py-3">
          <h2 className="text-sm font-semibold text-[#172B4D]">Service Status</h2>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full border-collapse text-left text-xs">
            <thead>
              <tr className="border-b border-[#E2E8F0] bg-[#F8FAFC] text-[11px] font-semibold uppercase tracking-wider text-[#64748B]">
                <th className="px-4 py-2.5">Component</th>
                <th className="px-4 py-2.5">Configuration / Details</th>
                <th className="px-4 py-2.5 text-right">State</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#E2E8F0]">
              {stackRows.map((row) => (
                <tr key={row.component} className="hover:bg-[#F8FAFC]">
                  <td className="px-4 py-2.5 font-medium text-[#172B4D]">{row.component}</td>
                  <td className="px-4 py-2.5 font-mono text-[11px] text-[#475569]">{row.value}</td>
                  <td className="px-4 py-2.5 text-right">
                    <span
                      className={`inline-block rounded px-2 py-0.5 text-[11px] font-medium ${
                        row.badge === 'ok'
                          ? 'bg-emerald-50 text-emerald-700'
                          : row.badge === 'warn'
                            ? 'bg-amber-50 text-amber-700'
                            : 'bg-slate-100 text-[#64748B]'
                      }`}
                    >
                      {row.badge === 'ok'
                        ? 'Operational'
                        : row.badge === 'warn'
                          ? 'Attention'
                          : 'Unavailable'}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Model Selection Table */}
      <div className="km-card overflow-hidden">
        <div className="border-b border-[#E2E8F0] px-4 py-3">
          <h2 className="text-sm font-semibold text-[#172B4D]">Configured OpenRouter Models</h2>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full border-collapse text-left text-xs">
            <thead>
              <tr className="border-b border-[#E2E8F0] bg-[#F8FAFC] text-[11px] font-semibold uppercase tracking-wider text-[#64748B]">
                <th className="px-4 py-2.5">Model</th>
                <th className="px-4 py-2.5">Model ID</th>
                <th className="px-4 py-2.5">Params</th>
                <th className="px-4 py-2.5 text-right">Context</th>
                <th className="px-4 py-2.5">Structured JSON</th>
                <th className="px-4 py-2.5">Role</th>
                <th className="px-4 py-2.5 text-right">Selection</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#E2E8F0]">
              {!status?.llm.model_profiles || status.llm.model_profiles.length === 0 ? (
                <tr>
                  <td colSpan={7} className="px-4 py-6 text-center text-xs text-[#64748B]">
                    Model list unavailable.
                  </td>
                </tr>
              ) : (
                status.llm.model_profiles.map((m) => {
                  const isActive = status.llm.active_model === m.id;
                  return (
                    <tr key={m.id} className="hover:bg-[#F8FAFC]">
                      <td className="px-4 py-2.5 font-medium text-[#172B4D]">{m.name}</td>
                      <td className="px-4 py-2.5 font-mono text-[11px] text-[#475569]">{m.id}</td>
                      <td className="px-4 py-2.5 text-[#475569]">{m.params}</td>
                      <td className="px-4 py-2.5 text-right font-mono text-[#475569]">
                        {(m.context / 1000).toFixed(0)}K
                      </td>
                      <td className="px-4 py-2.5">
                        <span
                          className={`rounded px-2 py-0.5 text-[11px] font-medium ${
                            m.structured_outputs
                              ? 'bg-emerald-50 text-emerald-700'
                              : 'bg-slate-100 text-[#64748B]'
                          }`}
                        >
                          {m.structured_outputs ? 'Supported' : 'No'}
                        </span>
                      </td>
                      <td className="px-4 py-2.5 text-[#64748B]">{m.role}</td>
                      <td className="px-4 py-2.5 text-right">
                        <button
                          type="button"
                          disabled={saving || isActive}
                          onClick={() => handleSelectModel(m.id)}
                          className={`rounded px-2.5 py-1 text-[11px] font-medium ${
                            isActive
                              ? 'bg-emerald-50 text-emerald-700'
                              : 'bg-[#2563EB] text-white hover:bg-[#1D4ED8]'
                          }`}
                        >
                          {isActive ? 'Active' : 'Use Model'}
                        </button>
                      </td>
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};
