import React, { useCallback, useEffect, useState } from 'react';
import { Activity, AlertTriangle, BarChart3, Cpu, Database } from 'lucide-react';
import { apiClient } from '../../api/client';
import type { AnalyticsData } from '../../types/system';
import { Badge, Card, EmptyState, ErrorBanner, StatTile } from '../ui/Primitives';

export const AnalyticsView: React.FC = () => {
  const [data, setData] = useState<AnalyticsData | null>(null);
  const [gestureFilter, setGestureFilter] = useState('');
  const [error, setError] = useState<string | null>(null);

  const loadAnalytics = useCallback(async () => {
    try {
      const res = await apiClient.getAnalytics();
      setData(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load analytics');
    }
  }, []);

  useEffect(() => {
    void loadAnalytics();
  }, [loadAnalytics]);

  if (error) return <ErrorBanner message={error} onRetry={loadAnalytics} />;
  if (!data) return null;

  const gestureEntries = Object.entries(data.gesture_counts)
    .filter(([name]) => !gestureFilter.trim() || name.toLowerCase().includes(gestureFilter.toLowerCase()))
    .sort((a, b) => b[1] - a[1]);
  const maxCount = Math.max(1, ...gestureEntries.map(([, c]) => c));
  const avgFps =
    data.performance_history.length > 0
      ? data.performance_history.reduce((acc, s) => acc + s.fps, 0) / data.performance_history.length
      : 0;
  const avgLatency =
    data.performance_history.length > 0
      ? data.performance_history.reduce((acc, s) => acc + s.latency_ms, 0) /
        data.performance_history.length
      : 0;

  // Theme-adaptive SVG polyline points for FPS & Latency
  const hist = data.performance_history;
  const maxHistFps = Math.max(30, ...hist.map((h) => h.fps));
  const fpsPoints = hist
    .map((h, i) => {
      const x = hist.length > 1 ? (i / (hist.length - 1)) * 300 : 150;
      const y = 76 - Math.min(70, (h.fps / maxHistFps) * 68);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    })
    .join(' ');

  return (
    <div className="space-y-5">
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <StatTile
          label="Total Recognitions"
          value={data.total_recognitions}
          sublabel="Live session detections"
          icon={<Activity className="h-5 w-5" />}
        />
        <StatTile
          label="Average FPS / Latency"
          value={`${avgFps.toFixed(1)} FPS`}
          sublabel={`${avgLatency.toFixed(1)} ms avg`}
          icon={<BarChart3 className="h-5 w-5" />}
        />
        <StatTile
          label="Dataset Samples"
          value={data.dataset.total_samples}
          sublabel={`${data.dataset.session_count} recording session(s)`}
          icon={<Database className="h-5 w-5" />}
        />
        <StatTile
          label="System Errors"
          value={data.error_count}
          sublabel="Logged in current session"
          icon={<AlertTriangle className="h-5 w-5" />}
        />
      </div>

      {/* Theme-Adaptive Telemetry Trend Chart */}
      <Card>
        <div className="flex items-center justify-between">
          <div>
            <h2 className="text-sm font-semibold text-slate-100">
              Live FPS &amp; Telemetry Trend
            </h2>
            <p className="text-xs text-slate-400">
              Adapts automatically to the active SnowLine / Mazea / Pinea / Obsidian palette
            </p>
          </div>
          <Badge tone="info">{hist.length} samples</Badge>
        </div>

        {hist.length === 0 ? (
          <div className="mt-3">
            <EmptyState
              title="No telemetry samples yet"
              description="Start Live Recognition to plot genuine FPS and latency curves."
            />
          </div>
        ) : (
          <div className="mt-4 rounded-lg border border-[var(--border-subtle)] bg-black/25 p-3">
            <svg viewBox="0 0 300 80" className="h-28 w-full">
              <polyline
                fill="none"
                stroke="var(--chart-primary)"
                strokeWidth="2.2"
                strokeLinecap="round"
                strokeLinejoin="round"
                points={fpsPoints}
              />
            </svg>
          </div>
        )}
      </Card>

      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        <Card className="lg:col-span-6">
          <div className="flex items-center justify-between gap-2">
            <div>
              <h2 className="text-sm font-semibold text-slate-100">Gesture Frequency</h2>
              <p className="text-xs text-slate-400">Counts from live recognition frames</p>
            </div>
            <input
              type="text"
              placeholder="Filter gesture..."
              value={gestureFilter}
              onChange={(e) => setGestureFilter(e.target.value)}
              className="w-36 rounded-lg border border-[var(--border-subtle)] bg-slate-950 px-2.5 py-1 text-xs text-slate-200"
            />
          </div>

          <div className="mt-4 space-y-2.5">
            {gestureEntries.length === 0 ? (
              <EmptyState
                title="No gesture counts yet"
                description="Run Live Recognition to collect real gesture frequency metrics."
              />
            ) : (
              gestureEntries.map(([name, count]) => (
                <div key={name} className="space-y-1 text-xs">
                  <div className="flex justify-between text-slate-200">
                    <span>{name}</span>
                    <span className="font-mono-num text-slate-400">{count}</span>
                  </div>
                  <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
                    <div
                      className="h-full rounded-full transition-all"
                      style={{
                        width: `${(count / maxCount) * 100}%`,
                        background: 'var(--chart-primary)',
                      }}
                    />
                  </div>
                </div>
              ))
            )}
          </div>
        </Card>

        <Card className="lg:col-span-6">
          <div className="flex items-center gap-2">
            <Cpu className="h-4 w-4 text-[var(--chart-secondary)]" />
            <h2 className="text-sm font-semibold text-slate-100">Model Performance Summary</h2>
          </div>
          <p className="mt-0.5 text-xs text-slate-400">Genuine evaluation metrics from ModelRegistry</p>

          <div className="mt-4 space-y-2.5">
            {data.models.length === 0 ? (
              <EmptyState
                title="No trained models registered"
                description="Train a custom model in Models & Training to view accuracy metrics."
              />
            ) : (
              data.models.map((m) => (
                <div
                  key={m.model_id}
                  className="flex items-center justify-between rounded-lg border border-[var(--border-subtle)] bg-slate-950/40 px-3 py-2.5 text-xs"
                >
                  <div>
                    <span className="font-semibold text-slate-100">
                      {m.model_name} v{m.version}
                    </span>
                    <span className="ml-2 text-slate-400">{m.algorithm}</span>
                  </div>
                  <div className="flex items-center gap-2 font-mono-num">
                    <Badge tone={m.is_active ? 'success' : 'neutral'}>
                      {m.is_active ? 'ACTIVE' : 'SAVED'}
                    </Badge>
                    <span style={{ color: 'var(--chart-primary)' }}>
                      {m.eval_accuracy != null
                        ? `${(m.eval_accuracy * 100).toFixed(1)}% eval`
                        : m.train_accuracy != null
                          ? `${(m.train_accuracy * 100).toFixed(1)}% train`
                          : '—'}
                    </span>
                  </div>
                </div>
              ))
            )}
          </div>
        </Card>
      </div>
    </div>
  );
};
