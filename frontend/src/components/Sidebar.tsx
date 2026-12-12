import React from 'react';
import {
  Cpu,
  LayoutDashboard,
  MessageSquare,
  Network,
  PanelLeftClose,
  PanelLeftOpen,
  Scale,
  Settings,
  Terminal,
  Upload,
  X,
} from 'lucide-react';

export type NavTab =
  | 'dashboard'
  | 'explore'
  | 'ingest'
  | 'graph'
  | 'compare'
  | 'lab'
  | 'architecture'
  | 'settings';

export interface NavItem {
  id: NavTab;
  label: string;
  icon: React.ElementType;
}

export const NAV_ITEMS: NavItem[] = [
  { id: 'dashboard', label: 'Dashboard', icon: LayoutDashboard },
  { id: 'explore', label: 'Explore & Copilot', icon: MessageSquare },
  { id: 'ingest', label: 'Ingest Studio', icon: Upload },
  { id: 'graph', label: 'Knowledge Graph', icon: Network },
  { id: 'compare', label: 'Compare Retrieval', icon: Scale },
  { id: 'lab', label: 'Query Lab', icon: Terminal },
  { id: 'architecture', label: 'LLM & Stack', icon: Cpu },
  { id: 'settings', label: 'Settings', icon: Settings },
];

interface SidebarProps {
  activeTab: NavTab;
  onSelectTab: (tab: NavTab) => void;
  collapsed: boolean;
  onToggleCollapse: () => void;
  mobileOpen: boolean;
  onCloseMobile: () => void;
}

export const Sidebar: React.FC<SidebarProps> = ({
  activeTab,
  onSelectTab,
  collapsed,
  onToggleCollapse,
  mobileOpen,
  onCloseMobile,
}) => {
  const handleSelect = (tab: NavTab) => {
    onSelectTab(tab);
    onCloseMobile();
  };

  const navContent = (isCollapsed: boolean) => (
    <div className="flex h-full flex-col justify-between bg-[#F8FAFC] border-r border-[#E2E8F0]">
      <div className="p-2.5">
        <div className={`mb-2 flex items-center ${isCollapsed ? 'justify-center' : 'justify-between px-2'}`}>
          {!isCollapsed && (
            <span className="text-[11px] font-semibold uppercase tracking-wider text-[#64748B]">
              Navigation
            </span>
          )}
          <button
            type="button"
            onClick={onToggleCollapse}
            title={isCollapsed ? 'Expand sidebar' : 'Collapse sidebar'}
            className="hidden rounded p-1 text-[#64748B] transition hover:bg-[#E2E8F0]/70 hover:text-[#172B4D] lg:inline-flex"
          >
            {isCollapsed ? <PanelLeftOpen className="h-4 w-4" /> : <PanelLeftClose className="h-4 w-4" />}
          </button>
        </div>

        <nav className="space-y-1" aria-label="Primary Navigation">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => handleSelect(item.id)}
                title={isCollapsed ? item.label : undefined}
                className={`flex w-full items-center gap-2.5 rounded-md px-2.5 py-2 text-[13px] font-medium transition ${
                  isCollapsed ? 'justify-center' : ''
                } ${
                  active
                    ? 'bg-[#2563EB] text-white shadow-xs'
                    : 'text-[#172B4D] hover:bg-[#E2E8F0]/60'
                }`}
              >
                <Icon className={`h-4 w-4 shrink-0 ${active ? 'text-white' : 'text-[#64748B]'}`} />
                {!isCollapsed && <span className="truncate">{item.label}</span>}
              </button>
            );
          })}
        </nav>
      </div>

      <div className="border-t border-[#E2E8F0] p-3">
        {isCollapsed ? (
          <div className="text-center font-mono text-[10px] text-[#64748B]" title="KnowledgeMesh v1.1.0">
            v1.1
          </div>
        ) : (
          <div className="text-[11px] leading-tight text-[#64748B]">
            <div className="font-semibold text-[#172B4D]">KnowledgeMesh</div>
            <div className="mt-0.5">Version 1.1.0</div>
          </div>
        )}
      </div>
    </div>
  );

  return (
    <>
      {/* Desktop & Tablet Fixed Sidebar */}
      <aside
        className={`hidden shrink-0 transition-[width] duration-150 md:block ${
          collapsed ? 'w-16' : 'w-60'
        }`}
      >
        {navContent(collapsed)}
      </aside>

      {/* Mobile Drawer Sidebar */}
      {mobileOpen && (
        <div className="fixed inset-0 z-40 flex md:hidden">
          <div
            className="fixed inset-0 bg-[#172B4D]/40"
            onClick={onCloseMobile}
            aria-hidden="true"
          />
          <aside className="relative z-50 flex w-60 flex-col bg-[#F8FAFC] shadow-lg">
            <div className="flex h-12 items-center justify-between border-b border-[#E2E8F0] bg-[#172B4D] px-3 text-white">
              <span className="text-sm font-semibold">KnowledgeMesh</span>
              <button
                type="button"
                onClick={onCloseMobile}
                aria-label="Close navigation"
                className="rounded p-1 text-slate-300 hover:bg-white/10 hover:text-white"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
            <div className="min-h-0 flex-1">{navContent(false)}</div>
          </aside>
        </div>
      )}
    </>
  );
};
