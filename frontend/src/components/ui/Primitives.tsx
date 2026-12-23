import type { ReactNode } from 'react';
import { AlertTriangle, Inbox, Loader2 } from 'lucide-react';

export function Card({
  children,
  className = '',
}: {
  children: ReactNode;
  className?: string;
}) {
  return (
    <div
      className={`glass-panel rounded-xl p-5 transition-colors duration-150 hover:border-white/15 ${className}`}
    >
      {children}
    </div>
  );
}

type BadgeTone = 'neutral' | 'info' | 'success' | 'warning' | 'danger';

const TONE_MAP: Record<BadgeTone, string> = {
  neutral: 'bg-slate-800/80 text-slate-300 border-slate-700/60',
  info: 'bg-sky-500/10 text-sky-300 border-sky-500/25',
  success: 'bg-emerald-500/10 text-emerald-300 border-emerald-500/25',
  warning: 'bg-amber-500/10 text-amber-300 border-amber-500/25',
  danger: 'bg-red-500/10 text-red-300 border-red-500/25',
};

export function Badge({
  children,
  tone = 'neutral',
}: {
  children: ReactNode;
  tone?: BadgeTone;
}) {
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-medium ${TONE_MAP[tone]}`}
    >
      {children}
    </span>
  );
}

export function Button({
  children,
  onClick,
  variant = 'secondary',
  disabled = false,
  className = '',
}: {
  children: ReactNode;
  onClick?: () => void;
  variant?: 'primary' | 'secondary' | 'danger';
  disabled?: boolean;
  className?: string;
}) {
  const styles = {
    primary: 'bg-sky-500 hover:bg-sky-400 text-slate-950 font-semibold',
    secondary: 'bg-slate-800/90 hover:bg-slate-700/90 text-slate-100 border border-white/10',
    danger: 'bg-red-500/15 hover:bg-red-500/25 text-red-300 border border-red-500/35',
  }[variant];

  return (
    <button
      type="button"
      disabled={disabled}
      onClick={onClick}
      className={`inline-flex items-center justify-center gap-2 rounded-lg px-3.5 py-2 text-sm transition-all duration-150 disabled:opacity-50 cursor-pointer ${styles} ${className}`}
    >
      {children}
    </button>
  );
}

export function StatTile({
  label,
  value,
  sublabel,
  icon,
}: {
  label: string;
  value: string | number;
  sublabel?: string;
  icon?: ReactNode;
}) {
  return (
    <Card className="flex items-start justify-between">
      <div>
        <p className="text-xs font-medium uppercase tracking-wider text-slate-400">{label}</p>
        <p className="mt-2 font-mono-num text-2xl font-semibold text-slate-50">{value}</p>
        {sublabel && <p className="mt-1 text-xs text-slate-400">{sublabel}</p>}
      </div>
      {icon && (
        <div className="rounded-lg border border-white/10 bg-slate-900/70 p-2.5 text-sky-400">
          {icon}
        </div>
      )}
    </Card>
  );
}

export function LoadingState({ label = 'Connecting to GestureAI backend...' }: { label?: string }) {
  return (
    <div className="flex flex-col items-center justify-center gap-3 py-16 text-slate-400">
      <Loader2 className="h-6 w-6 animate-spin text-sky-400" />
      <p className="text-sm">{label}</p>
    </div>
  );
}

export function ErrorBanner({ message, onRetry }: { message: string; onRetry?: () => void }) {
  return (
    <div className="flex items-center justify-between gap-4 rounded-xl border border-red-500/30 bg-red-500/10 px-4 py-3 text-sm text-red-200">
      <div className="flex items-center gap-2.5">
        <AlertTriangle className="h-4 w-4 shrink-0 text-red-400" />
        <span>{message}</span>
      </div>
      {onRetry && (
        <Button variant="secondary" onClick={onRetry} className="px-2.5 py-1 text-xs">
          Retry
        </Button>
      )}
    </div>
  );
}

export function EmptyState({
  title,
  description,
}: {
  title: string;
  description: string;
}) {
  return (
    <Card className="flex flex-col items-center justify-center py-12 text-center">
      <Inbox className="h-8 w-8 text-slate-500" />
      <h3 className="mt-3 text-sm font-semibold text-slate-200">{title}</h3>
      <p className="mt-1 max-w-md text-xs text-slate-400">{description}</p>
    </Card>
  );
}
