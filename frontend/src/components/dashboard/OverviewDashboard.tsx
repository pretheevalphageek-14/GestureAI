import React from 'react';
import {
  Activity,
  Camera,
  Cpu,
  Gauge,
  Hand,
  Languages,
  MonitorCog,
  Sparkles,
  Trash2,
} from 'lucide-react';
import type {
  HandSummary,
  NavRoute,
  NotificationItem,
  RecognitionMode,
  SystemStatus,
} from '../../types/system';
import { Badge, Button, Card, StatTile } from '../ui/Primitives';

interface OverviewDashboardProps {
  status: SystemStatus;
  notifications: NotificationItem[];
  onSwitchMode: (mode: RecognitionMode) => Promise<void>;
  onClearNotifications: () => Promise<void>;
  onNavigate: (route: NavRoute) => void;
}

const MODE_OPTIONS: { id: RecognitionMode; label: string }[] = [
  { id: 'recognition', label: 'Recognition' },
  { id: 'studio', label: 'Custom Studio' },
  { id: 'isl', label: 'ISL Sign' },
  { id: 'gesture_os', label: 'Gesture OS' },
];

const LEVEL_TONE: Record<NotificationItem['level'], 'info' | 'success' | 'warning' | 'danger'> = {
  info: 'info',
  success: 'success',
  warning: 'warning',
  error: 'danger',
};

function HandCard({ label, hand }: { label: string; hand: HandSummary }) {
  return (
    <div className="rounded-lg border border-[var(--border-subtle)] bg-slate-950/50 p-3.5">
      <div className="flex items-center justify-between">
        <span className="text-xs font-semibold uppercase tracking-wider text-slate-400">
          {label}
        </span>
        <Badge tone={hand.detected ? 'success' : 'neutral'}>
          {hand.detected ? 'TRACKING' : 'IDLE'}
        </Badge>
      </div>
      <div className="mt-2.5 flex items-baseline justify-between">
        <span className="text-base font-semibold text-slate-100">
          {hand.gesture === 'none' ? 'No gesture' : hand.gesture}
        </span>
        <span className="font-mono-num text-xs text-slate-400">
          {hand.detected ? `${Math.round(hand.confidence * 100)}%` : '—'}
        </span>
      </div>
      <p className="mt-1 text-xs text-slate-400">
        Extended fingers: <span className="font-mono-num text-slate-200">{hand.finger_count}</span>
      </p>
    </div>
  );
}

function formatTime(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  return date.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
}

export const OverviewDashboard: React.FC<OverviewDashboardProps> = ({
  status,
  notifications,
  onSwitchMode,
  onClearNotifications,
  onNavigate,
}) => {
  const history = status.performance_history;
  const maxFps = Math.max(30, ...history.map((s) => s.fps));

  return (
    <div className="space-y-5">
      {/* Top Real-Time Summary Row */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <StatTile
          label="Dual-Hand Tracking"
          value={`${status.hands_detected}/2`}
          sublabel={`Camera: ${status.camera_status}`}
          icon={<Hand className="h-5 w-5" />}
        />
        <StatTile
          label="Current Gesture"
          value={status.current_gesture === 'none' ? 'Idle' : status.current_gesture}
          sublabel={`Active mode: ${status.active_mode}`}
          icon={<Sparkles className="h-5 w-5" />}
        />
        <StatTile
          label="Pipeline Performance"
          value={`${status.fps.toFixed(1)} FPS`}
          sublabel={`Latency: ${status.latency_ms.toFixed(1)} ms`}
          icon={<Gauge className="h-5 w-5" />}
        />
        <StatTile
          label="Active Custom Model"
          value={status.studio.active_model_name ?? 'Predefined'}
          sublabel={`${status.studio.models_count} saved · ${status.studio.custom_gestures_count} gestures`}
          icon={<Cpu className="h-5 w-5" />}
        />
      </div>

      {/* Main Workspace Grid */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        {/* Left 7 columns: Hand Detection + Mode Switcher + Performance */}
        <div className="space-y-5 lg:col-span-7">
          <Card>
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h2 className="text-sm font-semibold text-slate-100">
                  Hand Detection &amp; Active Mode
                </h2>
                <p className="text-xs text-slate-400">
                  Independent left/right hand state and pipeline mode selection
                </p>
              </div>
              <div className="flex flex-wrap gap-1.5">
                {MODE_OPTIONS.map((m) => (
                  <Button
                    key={m.id}
                    variant={status.active_mode === m.id ? 'primary' : 'secondary'}
                    onClick={() => void onSwitchMode(m.id)}
                    className="px-2.5 py-1 text-xs"
                  >
                    {m.label}
                  </Button>
                ))}
              </div>
            </div>

            <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-2">
              <HandCard label="Left Hand" hand={status.left_hand} />
              <HandCard label="Right Hand" hand={status.right_hand} />
            </div>
          </Card>

          <Card>
            <div className="flex items-center justify-between">
              <div>
                <h2 className="text-sm font-semibold text-slate-100">Performance Overview</h2>
                <p className="text-xs text-slate-400">
                  Live FPS &amp; processing latency samples from the backend
                </p>
              </div>
              <Badge tone={history.length > 0 ? 'info' : 'neutral'}>
                {history.length} samples
              </Badge>
            </div>

            {history.length === 0 ? (
              <div className="mt-4 rounded-lg border border-dashed border-[var(--border-subtle)] bg-slate-950/30 p-5 text-center">
                <p className="text-xs text-slate-400">
                  No live telemetry samples recorded yet. Start the camera pipeline in Live
                  Recognition to stream real FPS and latency metrics.
                </p>
                <Button
                  variant="secondary"
                  onClick={() => onNavigate('live')}
                  className="mt-3 text-xs"
                >
                  Open Live Recognition
                </Button>
              </div>
            ) : (
              <div className="mt-4 space-y-2">
                <div className="flex h-24 items-end gap-1 rounded-lg border border-[var(--border-subtle)] bg-slate-950/50 p-2.5">
                  {history.map((sample, idx) => {
                    const heightPct = Math.max(8, Math.min(100, (sample.fps / maxFps) * 100));
                    return (
                      <div
                        key={`${sample.timestamp}-${idx}`}
                        title={`${sample.fps} FPS · ${sample.latency_ms} ms`}
                        className="flex-1 rounded-sm bg-sky-400/75 transition-all hover:bg-sky-300"
                        style={{ height: `${heightPct}%` }}
                      />
                    );
                  })}
                </div>
                <div className="flex justify-between text-[11px] text-slate-400 font-mono-num">
                  <span>Latest: {status.fps.toFixed(1)} FPS</span>
                  <span>Latency: {status.latency_ms.toFixed(2)} ms</span>
                </div>
              </div>
            )}
          </Card>
        </div>

        {/* Right 5 columns: Subsystem Status Matrix + Recent Activity */}
        <div className="space-y-5 lg:col-span-5">
          <Card>
            <h2 className="text-sm font-semibold text-slate-100">Subsystem Status</h2>
            <p className="text-xs text-slate-400">Genuine state reported by Phases 1–5 services</p>

            <div className="mt-4 space-y-2.5 text-xs">
              <div className="flex items-center justify-between rounded-lg border border-[var(--border-subtle)] bg-slate-950/40 px-3 py-2.5">
                <span className="flex items-center gap-2 text-slate-200">
                  <Camera className="h-4 w-4 text-sky-400" />
                  Vision &amp; Camera
                </span>
                <Badge tone={status.camera_status === 'RUNNING' ? 'success' : 'neutral'}>
                  {status.camera_status}
                </Badge>
              </div>

              <div className="flex items-center justify-between rounded-lg border border-[var(--border-subtle)] bg-slate-950/40 px-3 py-2.5">
                <span className="flex items-center gap-2 text-slate-200">
                  <Languages className="h-4 w-4 text-indigo-400" />
                  ISL Recognition ({status.isl.registered_signs} signs)
                </span>
                <Badge tone={status.isl.enabled ? 'success' : 'neutral'}>
                  {status.isl.enabled ? 'READY' : 'DISABLED'}
                </Badge>
              </div>

              <div className="flex items-center justify-between rounded-lg border border-[var(--border-subtle)] bg-slate-950/40 px-3 py-2.5">
                <span className="flex items-center gap-2 text-slate-200">
                  <MonitorCog className="h-4 w-4 text-amber-400" />
                  Gesture OS ({status.gesture_os.registered_actions} actions)
                </span>
                <Badge
                  tone={
                    status.gesture_os.state === 'enabled'
                      ? 'success'
                      : status.gesture_os.state === 'emergency_stopped'
                        ? 'danger'
                        : 'warning'
                  }
                >
                  {status.gesture_os.state.toUpperCase()}
                </Badge>
              </div>

              <div className="flex items-center justify-between rounded-lg border border-[var(--border-subtle)] bg-slate-950/40 px-3 py-2.5">
                <span className="flex items-center gap-2 text-slate-200">
                  <Activity className="h-4 w-4 text-emerald-400" />
                  Custom Studio ({status.studio.custom_gestures_count} gestures)
                </span>
                <Badge tone={status.studio.active_models_count > 0 ? 'info' : 'neutral'}>
                  {status.studio.active_models_count > 0 ? 'MODEL ACTIVE' : 'NO ACTIVE MODEL'}
                </Badge>
              </div>
            </div>
          </Card>

          <Card>
            <div className="flex items-center justify-between">
              <div>
                <h2 className="text-sm font-semibold text-slate-100">Recent Activity</h2>
                <p className="text-xs text-slate-400">Live system events &amp; alerts</p>
              </div>
              {notifications.length > 0 && (
                <Button
                  variant="secondary"
                  onClick={() => void onClearNotifications()}
                  className="px-2 py-1 text-xs text-slate-400 hover:text-slate-200"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                  Clear
                </Button>
              )}
            </div>

            <div className="mt-3 max-h-64 space-y-2 overflow-y-auto pr-1">
              {notifications.length === 0 ? (
                <p className="py-6 text-center text-xs text-slate-500">
                  No recent activity recorded.
                </p>
              ) : (
                notifications.slice(0, 8).map((item) => (
                  <div
                    key={item.id}
                    className="rounded-lg border border-[var(--border-subtle)] bg-slate-950/40 px-3 py-2"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-xs font-medium text-slate-200">{item.title}</span>
                      <div className="flex items-center gap-1.5">
                        <Badge tone={LEVEL_TONE[item.level]}>{item.level.toUpperCase()}</Badge>
                        <span className="font-mono-num text-[10px] text-slate-500">
                          {formatTime(item.timestamp)}
                        </span>
                      </div>
                    </div>
                    <p className="mt-1 text-xs text-slate-400">{item.message}</p>
                  </div>
                ))
              )}
            </div>
          </Card>
        </div>
      </div>
    </div>
  );
};
