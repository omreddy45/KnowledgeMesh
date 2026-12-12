import React, { useEffect, useState } from 'react';
import { api } from '../api';
import type { SystemStatus } from '../types';

interface Props {
  status: SystemStatus | null;
  onRefresh: () => Promise<void>;
}

export const Settings: React.FC<Props> = ({ status, onRefresh }) => {
  const [neo4jUri, setNeo4jUri] = useState(status?.neo4j.uri || 'bolt://localhost:7687');
  const [neo4jUser, setNeo4jUser] = useState(status?.neo4j.user || 'neo4j');
  const [neo4jPassword, setNeo4jPassword] = useState('');
  const [embeddingProvider, setEmbeddingProvider] = useState<'local' | 'openrouter'>(
    (status?.vector_store.embedding_provider as 'local' | 'openrouter') || 'local',
  );
  const [selectedModel, setSelectedModel] = useState(status?.llm.active_model || '');
  const [saving, setSaving] = useState(false);
  const [notice, setNotice] = useState<{ ok: boolean; msg: string } | null>(null);

  useEffect(() => {
    if (status?.neo4j.uri) setNeo4jUri(status.neo4j.uri);
    if (status?.neo4j.user) setNeo4jUser(status.neo4j.user);
    if (status?.vector_store.embedding_provider) {
      setEmbeddingProvider(
        status.vector_store.embedding_provider === 'openrouter' ? 'openrouter' : 'local',
      );
    }
    if (status?.llm.active_model) setSelectedModel(status.llm.active_model);
  }, [status]);

  const handleSaveDatabase = async (e: React.FormEvent) => {
    e.preventDefault();
    setSaving(true);
    setNotice(null);
    try {
      const res = await api.updateConfig({
        neo4j_uri: neo4jUri.trim(),
        neo4j_user: neo4jUser.trim(),
        ...(neo4jPassword ? { neo4j_password: neo4jPassword } : {}),
      });
      setNotice({
        ok: res.neo4j_connected,
        msg: res.neo4j_connected
          ? 'Connected to Neo4j Bolt. Non-secret URI/username persisted (password kept session-only).'
          : `Neo4j unreachable (${res.neo4j_error || 'offline'}). Using Local Mirror. URI/username persisted cleanly.`,
      });
      setNeo4jPassword('');
      await onRefresh();
    } catch (err) {
      setNotice({ ok: false, msg: err instanceof Error ? err.message : String(err) });
    } finally {
      setSaving(false);
    }
  };

  const handleSaveRuntime = async (e: React.FormEvent) => {
    e.preventDefault();
    setSaving(true);
    setNotice(null);
    try {
      const res = await api.updateConfig({
        embedding_provider: embeddingProvider,
        ...(selectedModel ? { openrouter_model: selectedModel } : {}),
      });
      setNotice({
        ok: !res.warning,
        msg: res.warning
          ? `Settings saved (${res.warning})`
          : 'Runtime model and embedding settings updated and persisted to data/runtime_config.json.',
      });
      await onRefresh();
    } catch (err) {
      setNotice({ ok: false, msg: err instanceof Error ? err.message : String(err) });
    } finally {
      setSaving(false);
    }
  };

  const models = status?.llm.model_profiles || [];

  return (
    <div className="mx-auto max-w-4xl space-y-5">
      <div>
        <h1 className="text-xl font-semibold tracking-tight text-[#172B4D]">Settings</h1>
        <p className="mt-0.5 text-sm text-[#64748B]">
          Database connection, embedding provider, and LLM configuration
        </p>
      </div>

      {notice && (
        <div
          className={`rounded border px-3.5 py-2 text-xs ${
            notice.ok
              ? 'border-emerald-200 bg-emerald-50 text-emerald-700'
              : 'border-amber-200 bg-amber-50 text-amber-800'
          }`}
        >
          {notice.msg}
        </div>
      )}

      {/* Database Connection */}
      <div className="km-card p-5">
        <div className="flex items-center justify-between border-b border-[#E2E8F0] pb-3">
          <h2 className="text-sm font-semibold text-[#172B4D]">Database Connection Status</h2>
          <span
            className={`rounded px-2 py-0.5 text-[11px] font-medium ${
              !status
                ? 'bg-slate-100 text-[#64748B]'
                : status.neo4j.connected
                  ? 'bg-emerald-50 text-emerald-700'
                  : 'bg-amber-50 text-amber-700'
            }`}
          >
            {!status ? 'Unavailable' : status.neo4j.connected ? 'Neo4j Connected' : 'Local Mirror'}
          </span>
        </div>

        <form onSubmit={handleSaveDatabase} className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-4">
          <div className="sm:col-span-2">
            <label className="mb-1 block text-[11px] font-medium text-[#64748B]">Neo4j URI</label>
            <input
              value={neo4jUri}
              onChange={(e) => setNeo4jUri(e.target.value)}
              placeholder="bolt://localhost:7687"
              className="w-full rounded-md border border-[#E2E8F0] bg-white px-3 py-2 font-mono text-xs text-[#172B4D] outline-none focus:border-[#2563EB]"
            />
          </div>
          <div>
            <label className="mb-1 block text-[11px] font-medium text-[#64748B]">Username</label>
            <input
              value={neo4jUser}
              onChange={(e) => setNeo4jUser(e.target.value)}
              placeholder="neo4j"
              className="w-full rounded-md border border-[#E2E8F0] bg-white px-3 py-2 font-mono text-xs text-[#172B4D] outline-none focus:border-[#2563EB]"
            />
          </div>
          <div>
            <label className="mb-1 block text-[11px] font-medium text-[#64748B]">Password</label>
            <input
              type="password"
              value={neo4jPassword}
              onChange={(e) => setNeo4jPassword(e.target.value)}
              placeholder="Enter password"
              className="w-full rounded-md border border-[#E2E8F0] bg-white px-3 py-2 font-mono text-xs text-[#172B4D] outline-none focus:border-[#2563EB]"
            />
          </div>
          <div className="flex justify-end sm:col-span-4">
            <button
              type="submit"
              disabled={saving}
              className="rounded-md bg-[#2563EB] px-4 py-2 text-xs font-medium text-white hover:bg-[#1D4ED8] disabled:opacity-50"
            >
              Test &amp; Connect Neo4j
            </button>
          </div>
        </form>
      </div>

      {/* Embedding Provider & Active LLM Model */}
      <div className="km-card p-5">
        <div className="border-b border-[#E2E8F0] pb-3">
          <h2 className="text-sm font-semibold text-[#172B4D]">Embedding Provider &amp; Active LLM</h2>
        </div>

        <form onSubmit={handleSaveRuntime} className="mt-4 grid grid-cols-1 gap-4 sm:grid-cols-2">
          <div>
            <label className="mb-1 block text-[11px] font-medium text-[#64748B]">
              Embedding Provider
            </label>
            <select
              value={embeddingProvider}
              onChange={(e) => setEmbeddingProvider(e.target.value as 'local' | 'openrouter')}
              className="w-full rounded-md border border-[#E2E8F0] bg-white px-3 py-2 text-xs text-[#172B4D] outline-none focus:border-[#2563EB]"
            >
              <option value="local">Local FastEmbed (BAAI/bge-small-en-v1.5)</option>
              <option value="openrouter">OpenRouter Embeddings API</option>
            </select>
          </div>

          <div>
            <label className="mb-1 block text-[11px] font-medium text-[#64748B]">
              Active LLM Model
            </label>
            <select
              value={selectedModel}
              onChange={(e) => setSelectedModel(e.target.value)}
              disabled={models.length === 0}
              className="w-full rounded-md border border-[#E2E8F0] bg-white px-3 py-2 font-mono text-xs text-[#172B4D] outline-none focus:border-[#2563EB]"
            >
              {models.length === 0 ? (
                <option value="">{status?.llm.active_model || 'Unavailable'}</option>
              ) : (
                models.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.name} ({m.id})
                  </option>
                ))
              )}
            </select>
          </div>

          <div className="flex justify-end sm:col-span-2">
            <button
              type="submit"
              disabled={saving}
              className="rounded-md bg-[#2563EB] px-4 py-2 text-xs font-medium text-white hover:bg-[#1D4ED8] disabled:opacity-50"
            >
              Apply Runtime Settings
            </button>
          </div>
        </form>
      </div>

      {/* Advanced Configuration Summary */}
      <div className="km-card">
        <div className="border-b border-[#E2E8F0] px-4 py-3">
          <h2 className="text-sm font-semibold text-[#172B4D]">Advanced Configuration</h2>
        </div>
        <div className="divide-y divide-[#E2E8F0] text-xs">
          <div className="flex items-center justify-between px-4 py-2.5">
            <span className="text-[#64748B]">Vector Dimension</span>
            <span className="font-mono text-[#172B4D]">
              {status ? `${status.vector_store.embedding_dimension}d (IndexFlatIP)` : 'Unavailable'}
            </span>
          </div>
          <div className="flex items-center justify-between px-4 py-2.5">
            <span className="text-[#64748B]">Fallback LLM Chain</span>
            <span className="max-w-md truncate font-mono text-[11px] text-[#172B4D]">
              {status?.llm.fallback_models?.length
                ? status.llm.fallback_models.join(', ')
                : 'Unavailable'}
            </span>
          </div>
          <div className="flex items-center justify-between px-4 py-2.5">
            <span className="text-[#64748B]">OpenRouter API Key</span>
            <span className="font-mono text-[#172B4D]">
              {!status
                ? 'Unavailable'
                : status.llm.openrouter_key?.configured
                  ? 'Configured in .env (masked)'
                  : 'Not configured'}
            </span>
          </div>
          <div className="flex items-center justify-between gap-4 px-4 py-2.5">
            <span className="text-[#64748B]">Settings Persistence</span>
            <span className="text-right font-mono text-[11px] text-[#172B4D]">
              {status?.config_meta
                ? `Persisted (${status.config_meta.persisted_fields.length}): ${status.config_meta.persisted_fields.join(', ') || 'none (using .env defaults)'}`
                : 'Using .env defaults'}
            </span>
          </div>
          <div className="flex items-center justify-between gap-4 px-4 py-2.5">
            <span className="text-[#64748B]">Secret Storage Policy</span>
            <span className="text-right text-[11px] text-[#475569]">
              Secrets (.env &amp; session passwords) are never written to runtime_config.json.
            </span>
          </div>
        </div>
      </div>
    </div>
  );
};
