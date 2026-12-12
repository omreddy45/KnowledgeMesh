import React, { useState } from 'react';
import {
  Bell,
  ChevronRight,
  GitFork,
  HelpCircle,
  Menu,
  RefreshCw,
  User,
} from 'lucide-react';
import type { SystemStatus } from '../types';

interface HeaderProps {
  pageTitle: string;
  status: SystemStatus | null;
  refreshing: boolean;
  onRefresh: () => void;
  onOpenMobileMenu: () => void;
  onOpenSettings: () => void;
}

export const Header: React.FC<HeaderProps> = ({
  pageTitle,
  status,
  refreshing,
  onRefresh,
  onOpenMobileMenu,
  onOpenSettings,
}) => {
  const [showAlerts, setShowAlerts] = useState(false);

  const neo4jConnected = Boolean(status?.neo4j.connected);
  const keyConfigured = Boolean(status?.llm.openrouter_key?.configured);
  const keyError = status?.llm.openrouter_key?.error as string | undefined;

  const alerts: Array<{ level: 'info' | 'warn'; text: string }> = [];
  if (status && !neo4jConnected) {
    alerts.push({
      level: 'info',
      text: 'Neo4j Bolt is offline; running on local NetworkX graph mirror.',
    });
  }
  if (status && (!keyConfigured || keyError)) {
    alerts.push({
      level: 'warn',
      text: keyError
        ? `OpenRouter key check failed: ${keyError}`
        : 'OpenRouter API key is not configured in .env.',
    });
  }

  return (
    <header className="relative z-30 flex h-12 shrink-0 items-center justify-between border-b border-[#0F1E38] bg-[#172B4D] px-4 text-white">
      {/* Left: Brand + Page Breadcrumb */}
      <div className="flex min-w-0 items-center gap-3">
        <button
          type="button"
          onClick={onOpenMobileMenu}
          aria-label="Open navigation"
          className="rounded p-1 text-slate-300 hover:bg-white/10 hover:text-white md:hidden"
        >
          <Menu className="h-4 w-4" />
        </button>

        <div className="flex items-center gap-2">
          <div className="flex h-7 w-7 items-center justify-center rounded bg-[#2563EB] text-white">
            <GitFork className="h-4 w-4" />
          </div>
          <span className="text-sm font-semibold tracking-tight text-white">KnowledgeMesh</span>
        </div>

        <div className="hidden items-center gap-1.5 text-xs text-slate-300 sm:flex">
          <ChevronRight className="h-3.5 w-3.5 text-slate-400" />
          <span className="truncate font-medium text-slate-100">{pageTitle}</span>
        </div>
      </div>

      {/* Right: Backend Status, Refresh, Notifications, Profile */}
      <div className="flex items-center gap-2">
        <div
          title={status?.neo4j.error || status?.neo4j.uri || 'Graph store status'}
          className="hidden items-center gap-1.5 rounded bg-white/10 px-2.5 py-1 text-[11px] font-medium text-slate-100 sm:inline-flex"
        >
          <span
            className={`h-2 w-2 rounded-full ${
              neo4jConnected ? 'bg-emerald-400' : 'bg-amber-400'
            }`}
          />
          <span>{neo4jConnected ? 'Neo4j Connected' : 'Local Mirror'}</span>
        </div>

        <button
          type="button"
          onClick={onRefresh}
          title="Refresh workspace status"
          className="rounded p-1.5 text-slate-300 transition hover:bg-white/10 hover:text-white"
        >
          <RefreshCw className={`h-4 w-4 ${refreshing ? 'animate-spin' : ''}`} />
        </button>

        <div className="relative">
          <button
            type="button"
            onClick={() => setShowAlerts((v) => !v)}
            title="System notifications"
            className="relative rounded p-1.5 text-slate-300 transition hover:bg-white/10 hover:text-white"
          >
            <Bell className="h-4 w-4" />
            {alerts.length > 0 && (
              <span className="absolute right-1 top-1 h-1.5 w-1.5 rounded-full bg-amber-400" />
            )}
          </button>

          {showAlerts && (
            <div className="absolute right-0 mt-2 w-72 rounded-md border border-[#E2E8F0] bg-white p-3 text-[#172B4D] shadow-md">
              <div className="mb-2 flex items-center justify-between border-b border-[#E2E8F0] pb-1.5">
                <span className="text-xs font-semibold">System Notices</span>
                <span className="text-[11px] text-[#64748B]">{alerts.length}</span>
              </div>
              {alerts.length === 0 ? (
                <p className="text-xs text-[#64748B]">All services operational.</p>
              ) : (
                <ul className="space-y-2">
                  {alerts.map((a, idx) => (
                    <li
                      key={idx}
                      className={`rounded border px-2.5 py-1.5 text-[11px] ${
                        a.level === 'warn'
                          ? 'border-amber-200 bg-amber-50 text-amber-800'
                          : 'border-slate-200 bg-slate-50 text-[#172B4D]'
                      }`}
                    >
                      {a.text}
                    </li>
                  ))}
                </ul>
              )}
            </div>
          )}
        </div>

        <button
          type="button"
          onClick={onOpenSettings}
          title="Stack & Configuration"
          className="hidden rounded p-1.5 text-slate-300 transition hover:bg-white/10 hover:text-white sm:inline-flex"
        >
          <HelpCircle className="h-4 w-4" />
        </button>

        <div
          title="Local Workspace"
          className="ml-1 flex items-center gap-1.5 rounded border border-white/15 bg-white/10 px-2 py-1 text-xs font-medium text-slate-100"
        >
          <User className="h-3.5 w-3.5 text-slate-200" />
          <span className="hidden sm:inline">Workspace</span>
        </div>
      </div>
    </header>
  );
};
