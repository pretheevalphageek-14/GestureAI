import { Bell, Palette, ShieldAlert } from 'lucide-react';
import { useTheme } from '../../themes/ThemeContext';
import { THEME_LIST, type ThemeId } from '../../themes/themeRegistry';
import type { SystemStatus } from '../../types/system';
import { Badge, Button } from '../ui/Primitives';

export function Header({
  title,
  status,
  notificationCount,
  onEmergencyStop,
  onOpenNotifications,
}: {
  title: string;
  status: SystemStatus | null;
  notificationCount: number;
  onEmergencyStop: () => void;
  onOpenNotifications?: () => void;
}) {
  const { themeId, setThemeId } = useTheme();
  const osState = status?.gesture_os.state ?? 'unknown';
  const osTone =
    osState === 'active' ? 'success' : osState === 'emergency_stopped' ? 'danger' : 'warning';

  return (
    <header
      style={{ background: 'var(--bg-header)' }}
      className="flex h-14 items-center justify-between border-b border-[var(--border-subtle)] px-6 backdrop-blur-xl"
    >
      <div className="flex items-center gap-3">
        <h1 className="text-base font-semibold text-slate-100">{title}</h1>
        {status && (
          <Badge tone="neutral">v{status.version}</Badge>
        )}
      </div>

      <div className="flex items-center gap-3">
        <div className="hidden sm:flex items-center gap-1.5 rounded-lg border border-[var(--border-subtle)] bg-black/25 px-2 py-1 text-xs">
          <Palette className="h-3.5 w-3.5 text-[var(--accent-primary)]" />
          <select
            aria-label="Active theme"
            value={themeId}
            onChange={(e) => setThemeId(e.target.value as ThemeId)}
            className="bg-transparent text-xs text-[var(--text-primary)] outline-none"
          >
            {THEME_LIST.map((t) => (
              <option key={t.id} value={t.id} className="bg-slate-950 text-slate-100">
                {t.name}
              </option>
            ))}
          </select>
        </div>

        <Badge tone={status?.camera_status === 'RUNNING' ? 'success' : 'neutral'}>
          Camera: {status?.camera_status ?? 'OFFLINE'}
        </Badge>
        <Badge tone={osTone}>OS: {osState.toUpperCase()}</Badge>

        <button
          type="button"
          onClick={onOpenNotifications}
          aria-label="Open notifications"
          className="relative rounded-lg border border-white/10 bg-slate-900/70 p-2 text-slate-300 hover:bg-slate-800 hover:text-white transition-colors"
        >
          <Bell className="h-4 w-4" />
          {notificationCount > 0 && (
            <span className="absolute -right-1 -top-1 flex h-4 min-w-4 items-center justify-center rounded-full bg-sky-500 px-1 text-[10px] font-bold text-slate-950">
              {notificationCount}
            </span>
          )}
        </button>

        <Button variant="danger" onClick={onEmergencyStop} className="py-1.5 text-xs">
          <ShieldAlert className="h-3.5 w-3.5" />
          Emergency Stop
        </Button>
      </div>
    </header>
  );
}
