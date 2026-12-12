import React, { useCallback, useEffect, useMemo, useState } from 'react';
import { api } from './api';
import { ArchitectureLab } from './components/ArchitectureLab';
import { ArenaCompare } from './components/ArenaCompare';
import { ChatCopilot } from './components/ChatCopilot';
import { CypherVectorLab } from './components/CypherVectorLab';
import { Dashboard, type ActivityEntry } from './components/Dashboard';
import { Header } from './components/Header';
import { IngestStudio } from './components/IngestStudio';
import { KnowledgeGraphCanvas } from './components/KnowledgeGraphCanvas';
import { Settings } from './components/Settings';
import { NAV_ITEMS, Sidebar, type NavTab } from './components/Sidebar';
import type {
  DemoPreset,
  DocumentMeta,
  GraphSnapshot,
  SubgraphContext,
  SystemStatus,
} from './types';

export function App() {
  const [tab, setTab] = useState<NavTab>('dashboard');
  const [sidebarCollapsed, setSidebarCollapsed] = useState(false);
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const [status, setStatus] = useState<SystemStatus | null>(null);
  const [graph, setGraph] = useState<GraphSnapshot | null>(null);
  const [documents, setDocuments] = useState<DocumentMeta[]>([]);
  const [presets, setPresets] = useState<DemoPreset[]>([]);
  const [loading, setLoading] = useState(false);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [sessionActivity, setSessionActivity] = useState<ActivityEntry[]>([]);

  const [activeSubgraph, setActiveSubgraph] = useState<SubgraphContext | null>(null);
  const [focusedNodeId, setFocusedNodeId] = useState<string | null>(null);
  const [draftPrompt, setDraftPrompt] = useState<string | undefined>(undefined);

  const recordActivity = useCallback(
    (title: string, detail: string, entryStatus: ActivityEntry['status'] = 'info') => {
      setSessionActivity((prev) => [
        {
          id: `act_${Date.now()}_${Math.random().toString(36).slice(2, 6)}`,
          title,
          detail,
          timestamp: new Date().toISOString(),
          status: entryStatus,
        },
        ...prev.slice(0, 14),
      ]);
    },
    [],
  );

  const refreshAll = useCallback(async () => {
    setLoading(true);
    setLoadError(null);
    try {
      const [st, gr, docs, pre] = await Promise.all([
        api.getStatus(),
        api.getGraph(),
        api.getDocuments(),
        api.getDemoPresets(),
      ]);
      setStatus(st);
      setGraph(gr);
      setDocuments(docs.documents);
      setPresets(pre.presets);
    } catch (err) {
      setLoadError(err instanceof Error ? err.message : 'Failed to reach backend API');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    refreshAll().catch(console.error);
  }, [refreshAll]);

  const highlightedNodeIds = useMemo(
    () => new Set((activeSubgraph?.nodes || []).map((n) => n.id)),
    [activeSubgraph],
  );
  const highlightedEdgeIds = useMemo(
    () => new Set((activeSubgraph?.edges || []).map((e) => e.id)),
    [activeSubgraph],
  );
  const seedNodeIds = useMemo(
    () => new Set(activeSubgraph?.seed_ids || []),
    [activeSubgraph],
  );

  const currentPageTitle = useMemo(
    () => NAV_ITEMS.find((item) => item.id === tab)?.label || 'Dashboard',
    [tab],
  );

  return (
    <div className="flex h-screen w-screen flex-col overflow-hidden bg-[#F5F7FA] text-[#172B4D]">
      <Header
        pageTitle={currentPageTitle}
        status={status}
        refreshing={loading}
        onRefresh={() => {
          refreshAll().then(() =>
            recordActivity('Refreshed workspace status', 'Synchronized graph, vector, and LLM telemetry'),
          );
        }}
        onOpenMobileMenu={() => setMobileMenuOpen(true)}
        onOpenSettings={() => setTab('settings')}
      />

      <div className="flex min-h-0 flex-1 overflow-hidden">
        <Sidebar
          activeTab={tab}
          onSelectTab={setTab}
          collapsed={sidebarCollapsed}
          onToggleCollapse={() => setSidebarCollapsed((c) => !c)}
          mobileOpen={mobileMenuOpen}
          onCloseMobile={() => setMobileMenuOpen(false)}
        />

        <main className="min-w-0 flex-1 overflow-y-auto p-4 md:p-6">
          {loadError && (
            <div className="mx-auto mb-4 max-w-7xl rounded-md border border-rose-200 bg-rose-50 px-4 py-2.5 text-xs text-rose-700">
              Backend connection error: {loadError}
            </div>
          )}

          {tab === 'dashboard' && (
            <Dashboard
              status={status}
              graph={graph}
              documents={documents}
              sessionActivity={sessionActivity}
              loading={loading}
              onNavigate={setTab}
            />
          )}

          {tab === 'explore' && (
            <div className="mx-auto flex h-[calc(100vh-5.5rem)] max-w-7xl flex-col gap-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h1 className="text-xl font-semibold tracking-tight text-[#172B4D]">
                    Explore &amp; Copilot
                  </h1>
                  <p className="text-xs text-[#64748B]">
                    Graph exploration and grounded question answering
                  </p>
                </div>
                {activeSubgraph && (
                  <button
                    type="button"
                    onClick={() => setActiveSubgraph(null)}
                    className="rounded border border-[#E2E8F0] bg-white px-2.5 py-1 text-xs font-medium text-[#172B4D] hover:bg-[#F8FAFC]"
                  >
                    Clear Highlight
                  </button>
                )}
              </div>

              <div className="grid min-h-0 flex-1 grid-cols-1 gap-4 lg:grid-cols-12">
                <div className="h-[44vh] min-h-0 lg:col-span-7 lg:h-full">
                  <KnowledgeGraphCanvas
                    graph={graph}
                    highlightedNodeIds={highlightedNodeIds}
                    highlightedEdgeIds={highlightedEdgeIds}
                    seedNodeIds={seedNodeIds}
                    focusedNodeId={focusedNodeId}
                    onSelectNode={setFocusedNodeId}
                    onAskAboutEntity={(name) => setDraftPrompt(name)}
                  />
                </div>
                <div className="min-h-0 flex-1 lg:col-span-5 lg:h-full">
                  <ChatCopilot
                    graph={graph}
                    activeModel={status?.llm.active_model || ''}
                    draftPrompt={draftPrompt}
                    onClearDraft={() => setDraftPrompt(undefined)}
                    onHighlightSubgraph={setActiveSubgraph}
                    onFocusNode={setFocusedNodeId}
                  />
                </div>
              </div>
            </div>
          )}

          {tab === 'ingest' && (
            <IngestStudio
              documents={documents}
              presets={presets}
              status={status}
              onRefresh={refreshAll}
            />
          )}

          {tab === 'graph' && (
            <div className="mx-auto flex h-[calc(100vh-5.5rem)] max-w-7xl flex-col gap-3">
              <div className="flex items-center justify-between gap-2">
                <div>
                  <h1 className="text-xl font-semibold tracking-tight text-[#172B4D]">
                    Knowledge Graph
                  </h1>
                  <p className="text-xs text-[#64748B]">
                    Interactive entity and relationship explorer
                  </p>
                </div>
                {activeSubgraph && (
                  <button
                    type="button"
                    onClick={() => setActiveSubgraph(null)}
                    className="rounded border border-[#E2E8F0] bg-white px-2.5 py-1 text-xs font-medium text-[#172B4D] hover:bg-[#F8FAFC]"
                  >
                    Clear Highlight
                  </button>
                )}
              </div>
              <div className="min-h-0 flex-1">
                <KnowledgeGraphCanvas
                  graph={graph}
                  highlightedNodeIds={highlightedNodeIds}
                  highlightedEdgeIds={highlightedEdgeIds}
                  seedNodeIds={seedNodeIds}
                  focusedNodeId={focusedNodeId}
                  onSelectNode={setFocusedNodeId}
                  onAskAboutEntity={(name) => {
                    setDraftPrompt(name);
                    setTab('explore');
                  }}
                />
              </div>
            </div>
          )}

          {tab === 'compare' && (
            <div className="h-[calc(100vh-5.5rem)]">
              <ArenaCompare
                graph={graph}
                activeModel={status?.llm.active_model || ''}
              />
            </div>
          )}

          {tab === 'lab' && (
            <div className="h-[calc(100vh-5.5rem)]">
              <CypherVectorLab
                neo4jConnected={Boolean(status?.neo4j.connected)}
                onRefresh={refreshAll}
              />
            </div>
          )}

          {tab === 'architecture' && <ArchitectureLab status={status} onRefresh={refreshAll} />}

          {tab === 'settings' && <Settings status={status} onRefresh={refreshAll} />}
        </main>
      </div>
    </div>
  );
}

export default App;
