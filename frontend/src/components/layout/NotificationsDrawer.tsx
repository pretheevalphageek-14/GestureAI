import React, { useState } from 'react';
import { Trash2, X } from 'lucide-react';
import type { NotificationItem } from '../../types/system';
import { Badge, Button } from '../ui/Primitives';

interface NotificationsDrawerProps {
  open: boolean;
  items: NotificationItem[];
  onClose: () => void;
  onClear: () => Promise<void>;
}

const LEVEL_TONE: Record<NotificationItem['level'], 'info' | 'success' | 'warning' | 'danger'> = {
  info: 'info',
  success: 'success',
  warning: 'warning',
  error: 'danger',
};

export const NotificationsDrawer: React.FC<NotificationsDrawerProps> = ({
  open,
  items,
  onClose,
  onClear,
}) => {
  const [filter, setFilter] = useState<'all' | NotificationItem['level']>('all');
  if (!open) return null;

  const filtered = filter === 'all' ? items : items.filter((n) => n.level === filter);

  return (
    <div className="fixed inset-0 z-50 flex justify-end bg-black/50 backdrop-blur-xs">
      <div className="flex h-full w-full max-w-md flex-col border-l border-[var(--border-subtle)] bg-[#0e121c] p-5 shadow-2xl">
        <div className="flex items-center justify-between">
          <div>
            <h2 className="text-sm font-semibold text-slate-100">Notifications &amp; Activity</h2>
            <p className="text-xs text-slate-400">{items.length} recorded event(s)</p>
          </div>
          <div className="flex items-center gap-1.5">
            {items.length > 0 && (
              <Button variant="secondary" onClick={() => void onClear()} className="px-2 py-1 text-xs">
                <Trash2 className="h-3.5 w-3.5" /> Clear
              </Button>
            )}
            <Button variant="secondary" onClick={onClose} className="px-2 py-1 text-xs">
              <X className="h-3.5 w-3.5" />
            </Button>
          </div>
        </div>

        <div className="mt-3 flex gap-1.5">
          {(['all', 'info', 'success', 'warning', 'error'] as const).map((lvl) => (
            <Button
              key={lvl}
              variant={filter === lvl ? 'primary' : 'secondary'}
              onClick={() => setFilter(lvl)}
              className="px-2.5 py-1 text-[11px] capitalize"
            >
              {lvl}
            </Button>
          ))}
        </div>

        <div className="mt-4 flex-1 space-y-2 overflow-y-auto pr-1">
          {filtered.length === 0 ? (
            <p className="py-10 text-center text-xs text-slate-500">No matching notifications.</p>
          ) : (
            filtered.map((n) => (
              <div
                key={n.id}
                className="rounded-lg border border-[var(--border-subtle)] bg-slate-950/50 p-3 text-xs"
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="font-semibold text-slate-200">{n.title}</span>
                  <Badge tone={LEVEL_TONE[n.level]}>{n.level.toUpperCase()}</Badge>
                </div>
                <p className="mt-1 text-slate-400">{n.message}</p>
              </div>
            ))
          )}
        </div>
      </div>
    </div>
  );
};
