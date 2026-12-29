import type { ReactNode } from 'react';
import {
  Activity,
  BarChart3,
  Brain,
  Cpu,
  Hand,
  Languages,
  LayoutDashboard,
  Monitor,
  Settings,
  Sparkles,
  UserCircle,
  PanelLeftClose,
  PanelLeftOpen,
} from 'lucide-react';
import type { NavRoute } from '../../types/system';

interface NavItem {
  id: NavRoute;
  label: string;
  icon: ReactNode;
}

const NAV_ITEMS: NavItem[] = [
  { id: 'overview', label: 'Overview', icon: <LayoutDashboard className="h-4 w-4" /> },
  { id: 'holo-desk', label: 'Holo Desk', icon: <Sparkles className="h-4 w-4" /> },
  { id: 'live', label: 'Live Recognition', icon: <Activity className="h-4 w-4" /> },
  { id: 'studio', label: 'Gesture Studio', icon: <Sparkles className="h-4 w-4" /> },
  { id: 'models', label: 'Models & Training', icon: <Cpu className="h-4 w-4" /> },
  { id: 'isl', label: 'ISL Translator', icon: <Languages className="h-4 w-4" /> },
  { id: 'gesture-os', label: 'Gesture OS', icon: <Monitor className="h-4 w-4" /> },
  { id: 'intelligence', label: 'AI Intelligence', icon: <Brain className="h-4 w-4" /> },
  { id: 'analytics', label: 'Analytics', icon: <BarChart3 className="h-4 w-4" /> },
  { id: 'profiles', label: 'Profiles', icon: <UserCircle className="h-4 w-4" /> },
  { id: 'settings', label: 'Settings', icon: <Settings className="h-4 w-4" /> },
];

export function Sidebar({
  activeRoute,
  onSelect,
  collapsed,
  onToggleCollapse,
}: {
  activeRoute: NavRoute;
  onSelect: (route: NavRoute) => void;
  collapsed: boolean;
  onToggleCollapse: () => void;
}) {
  return (
    <aside
      style={{ background: 'var(--bg-sidebar)' }}
      className={`flex h-full flex-col border-r border-[var(--border-subtle)] backdrop-blur-xl transition-all duration-200 ${
        collapsed ? 'w-16' : 'w-60'
      }`}
    >
      <div className="flex h-14 items-center justify-between border-b border-white/10 px-4">
        {!collapsed && (
          <div className="flex items-center gap-2.5">
            <div className="flex h-7 w-7 items-center justify-center rounded-lg bg-sky-500/15 text-sky-400 border border-sky-500/30">
              <Hand className="h-4 w-4" />
            </div>
            <span className="text-sm font-semibold tracking-tight text-slate-100">
              GestureAI
            </span>
          </div>
        )}
        <button
          type="button"
          onClick={onToggleCollapse}
          aria-label="Toggle sidebar"
          className="rounded-md p-1.5 text-slate-400 hover:bg-white/5 hover:text-slate-200 cursor-pointer"
        >
          {collapsed ? <PanelLeftOpen className="h-4 w-4" /> : <PanelLeftClose className="h-4 w-4" />}
        </button>
      </div>

      <nav className="flex-1 space-y-1 p-2.5">
        {NAV_ITEMS.map((item) => {
          const active = item.id === activeRoute;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => onSelect(item.id)}
              title={collapsed ? item.label : undefined}
              className={`flex w-full items-center gap-3 rounded-lg px-3 py-2 text-sm font-medium transition-colors cursor-pointer ${
                active
                  ? 'bg-sky-500/15 text-sky-300 border border-sky-500/25'
                  : 'text-slate-400 hover:bg-white/5 hover:text-slate-200 border border-transparent'
              }`}
            >
              {item.icon}
              {!collapsed && <span>{item.label}</span>}
            </button>
          );
        })}
      </nav>
    </aside>
  );
}
