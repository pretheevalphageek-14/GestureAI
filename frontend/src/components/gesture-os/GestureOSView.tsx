import React, { useCallback, useEffect, useState } from 'react';
import { MonitorCog, Power, PowerOff, RotateCcw, ShieldAlert } from 'lucide-react';
import { apiClient } from '../../api/client';
import type { GestureOSState } from '../../types/system';
import { Badge, Button, Card, ErrorBanner } from '../ui/Primitives';

interface GestureOSViewProps {
  onRefreshSystem: () => Promise<void>;
}

export const GestureOSView: React.FC<GestureOSViewProps> = ({ onRefreshSystem }) => {
  const [osState, setOsState] = useState<GestureOSState | null>(null);
  const [error, setError] = useState<string | null>(null);

  const loadState = useCallback(async () => {
    try {
      const data = await apiClient.getGestureOSState();
      setOsState(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load Gesture OS state');
    }
  }, []);

  useEffect(() => {
    void loadState();
    const timer = window.setInterval(() => {
      void loadState();
    }, 1000);
    return () => window.clearInterval(timer);
  }, [loadState]);

  const handleEnable = async () => {
    setError(null);
    try {
      const data = await apiClient.enableGestureOS();
      setOsState(data);
      await onRefreshSystem();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Cannot enable Gesture OS');
    }
  };

  const handleDisable = async () => {
    setError(null);
    try {
      const data = await apiClient.disableGestureOS();
      setOsState(data);
      await onRefreshSystem();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Cannot disable Gesture OS');
    }
  };

  const handleResetEStop = async () => {
    setError(null);
    try {
      const data = await apiClient.resetGestureOSEStop();
      setOsState(data);
      await onRefreshSystem();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to reset emergency stop');
    }
  };

  const handleConfigChange = async (patch: {
    cursor_control_enabled?: boolean;
    mouse_sensitivity?: number;
    scroll_speed?: number;
    pinch_threshold?: number;
  }) => {
    setError(null);
    try {
      const data = await apiClient.updateGestureOSConfig(patch);
      setOsState(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to update Gesture OS config');
    }
  };

  const handleToggleMapping = async (mappingId: string) => {
    setError(null);
    try {
      const data = await apiClient.toggleGestureOSMapping(mappingId);
      setOsState(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to toggle mapping');
    }
  };

  const isActive = osState?.state === 'active';
  const isEStopped = osState?.state === 'emergency_stopped';
  const statusLabel = osState?.status_label ?? (osState?.state ?? 'disabled').toUpperCase();

  return (
    <div className="space-y-5">
      {(error || osState?.last_error) && (
        <ErrorBanner message={error ?? osState?.last_error ?? 'OS error'} onRetry={loadState} />
      )}

      <Card>
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <MonitorCog className="h-5 w-5 text-[var(--accent-primary)]" />
            <div>
              <div className="flex items-center gap-2">
                <h2 className="text-xs font-semibold uppercase tracking-wider text-[var(--text-primary)]">
                  Gesture OS Master Control
                </h2>
                <Badge
                  tone={
                    isActive
                      ? 'success'
                      : isEStopped
                        ? 'danger'
                        : statusLabel === 'READY'
                          ? 'info'
                          : 'warning'
                  }
                >
                  {statusLabel}
                </Badge>
              </div>
              <p className="mt-0.5 text-xs text-[var(--text-secondary)]">
                Requires explicit user activation. Executes authorized Windows interactions via backend OS adapter whenever active and Live Recognition is running.
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2">
            {isEStopped ? (
              <Button variant="secondary" onClick={() => void handleResetEStop()}>
                <RotateCcw className="h-3.5 w-3.5" /> Reset Emergency Stop
              </Button>
            ) : isActive ? (
              <Button variant="secondary" onClick={() => void handleDisable()}>
                <PowerOff className="h-3.5 w-3.5" /> Disable Gesture OS
              </Button>
            ) : (
              <Button variant="primary" onClick={() => void handleEnable()}>
                <Power className="h-3.5 w-3.5" /> Enable Gesture OS
              </Button>
            )}
            <Button
              variant="danger"
              onClick={() => void apiClient.triggerEmergencyStop().then(loadState).then(onRefreshSystem)}
            >
              <ShieldAlert className="h-3.5 w-3.5" /> E-Stop
            </Button>
          </div>
        </div>
      </Card>

      {osState && (
        <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
          <Card className="lg:col-span-5">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-[var(--text-primary)]">
              Controller Tuning &amp; Live Execution
            </h3>
            <p className="text-xs text-[var(--text-secondary)]">
              Virtual mouse, pinch-click, drag, and scroll parameters
            </p>

            <div className="mt-4 space-y-4 text-xs">
              <label className="flex items-center justify-between text-[var(--text-primary)]">
                <span>Virtual Mouse Cursor Control</span>
                <input
                  type="checkbox"
                  checked={osState.cursor_control_enabled}
                  onChange={(e) =>
                    void handleConfigChange({ cursor_control_enabled: e.target.checked })
                  }
                />
              </label>

              <div>
                <div className="flex justify-between text-[var(--text-secondary)]">
                  <span>Mouse Sensitivity</span>
                  <span className="font-mono-num text-[var(--text-primary)]">
                    {osState.mouse_sensitivity.toFixed(2)}x
                  </span>
                </div>
                <input
                  type="range"
                  min={0.3}
                  max={3.0}
                  step={0.1}
                  value={osState.mouse_sensitivity}
                  onChange={(e) =>
                    void handleConfigChange({ mouse_sensitivity: Number(e.target.value) })
                  }
                  className="mt-1 w-full accent-[var(--accent-primary)]"
                />
              </div>

              <div>
                <div className="flex justify-between text-[var(--text-secondary)]">
                  <span>Scroll Speed</span>
                  <span className="font-mono-num text-[var(--text-primary)]">
                    {osState.scroll_speed.toFixed(0)}
                  </span>
                </div>
                <input
                  type="range"
                  min={200}
                  max={2500}
                  step={50}
                  value={osState.scroll_speed}
                  onChange={(e) =>
                    void handleConfigChange({ scroll_speed: Number(e.target.value) })
                  }
                  className="mt-1 w-full accent-[var(--accent-primary)]"
                />
              </div>

              <div>
                <div className="flex justify-between text-[var(--text-secondary)]">
                  <span>Pinch Click Threshold</span>
                  <span className="font-mono-num text-[var(--text-primary)]">
                    {osState.pinch_threshold.toFixed(2)}
                  </span>
                </div>
                <input
                  type="range"
                  min={0.15}
                  max={0.45}
                  step={0.01}
                  value={osState.pinch_threshold}
                  onChange={(e) =>
                    void handleConfigChange({ pinch_threshold: Number(e.target.value) })
                  }
                  className="mt-1 w-full accent-[var(--accent-primary)]"
                />
              </div>

              {osState.last_report && (
                <div className="border-t border-[var(--border-subtle)] pt-3 font-mono text-[11px]">
                  <div className="text-[var(--text-secondary)]">
                    Cursor:{' '}
                    <span className="text-[var(--text-primary)]">
                      {osState.last_report.cursor_pos
                        ? `${osState.last_report.cursor_pos[0]}, ${osState.last_report.cursor_pos[1]}`
                        : '—'}
                    </span>{' '}
                    · Drag: <span className="text-[var(--text-primary)]">{osState.last_report.drag_state}</span>
                  </div>
                </div>
              )}
            </div>
          </Card>

          <Card className="lg:col-span-7">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-[var(--text-primary)]">
              Gesture-to-Action Mappings ({osState.mappings.length})
            </h3>
            <p className="text-xs text-[var(--text-secondary)]">
              Click any mapping to enable/disable. Right-hand index finger moves cursor when enabled; pinch clicks.
            </p>

            <div className="mt-3 space-y-1.5 text-xs">
              {osState.mappings.map((m) => (
                <div
                  key={m.mapping_id}
                  className="flex items-center justify-between border border-[var(--border-subtle)] bg-black/40 px-3 py-2"
                >
                  <div>
                    <span className="font-semibold text-[var(--text-primary)]">{m.gesture}</span>{' '}
                    <span className="text-[var(--text-secondary)]">({m.hand}) →</span>{' '}
                    <span className="font-mono text-[var(--accent-primary)]">{m.action}</span>
                  </div>
                  <div className="flex items-center gap-2">
                    <span className="font-mono-num text-[11px] text-[var(--text-secondary)]">
                      {m.cooldown_sec}s
                    </span>
                    <Button
                      variant={m.enabled ? 'primary' : 'secondary'}
                      onClick={() => void handleToggleMapping(m.mapping_id)}
                      className="px-2 py-0.5 text-[11px]"
                    >
                      {m.enabled ? 'ON' : 'OFF'}
                    </Button>
                  </div>
                </div>
              ))}
            </div>

            {osState.capabilities && (
              <div className="mt-4 border-t border-[var(--border-subtle)] pt-3">
                <h4 className="text-[11px] font-semibold uppercase tracking-wider text-[var(--text-secondary)]">
                  Platform Capabilities
                </h4>
                <div className="mt-2 flex flex-wrap gap-1.5">
                  {Object.entries(osState.capabilities).map(([cap, ok]) => (
                    <Badge key={cap} tone={ok ? 'success' : 'neutral'}>
                      {cap}: {ok ? 'SUPPORTED' : 'UNSUPPORTED'}
                    </Badge>
                  ))}
                </div>
              </div>
            )}
          </Card>
        </div>
      )}
    </div>
  );
};
