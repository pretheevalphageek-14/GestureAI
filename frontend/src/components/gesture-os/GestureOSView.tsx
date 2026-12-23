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

  const isActive = osState?.state === 'active';
  const isEStopped = osState?.state === 'emergency_stopped';

  return (
    <div className="space-y-5">
      {error && <ErrorBanner message={error} onRetry={loadState} />}

      <Card>
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <MonitorCog className="h-5 w-5 text-amber-400" />
            <div>
              <div className="flex items-center gap-2">
                <h2 className="text-sm font-semibold text-slate-100">Gesture OS Master Control</h2>
                <Badge tone={isActive ? 'success' : isEStopped ? 'danger' : 'warning'}>
                  {(osState?.state ?? 'disabled').toUpperCase()}
                </Badge>
              </div>
              <p className="text-xs text-slate-400">
                Disabled by default on startup for safety. Explicit activation required.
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
            <h3 className="text-sm font-semibold text-slate-100">Controller Tuning</h3>
            <p className="text-xs text-slate-400">Virtual mouse, click, and scroll parameters</p>

            <div className="mt-4 space-y-4 text-xs">
              <label className="flex items-center justify-between text-slate-200">
                <span>Virtual Mouse Cursor Control</span>
                <input
                  type="checkbox"
                  checked={osState.cursor_control_enabled}
                  onChange={(e) => void handleConfigChange({ cursor_control_enabled: e.target.checked })}
                />
              </label>

              <div>
                <div className="flex justify-between text-slate-300">
                  <span>Mouse Sensitivity</span>
                  <span className="font-mono-num">{osState.mouse_sensitivity.toFixed(2)}x</span>
                </div>
                <input
                  type="range"
                  min={0.3}
                  max={3.0}
                  step={0.1}
                  value={osState.mouse_sensitivity}
                  onChange={(e) => void handleConfigChange({ mouse_sensitivity: Number(e.target.value) })}
                  className="mt-1 w-full accent-sky-400"
                />
              </div>

              <div>
                <div className="flex justify-between text-slate-300">
                  <span>Scroll Speed</span>
                  <span className="font-mono-num">{osState.scroll_speed.toFixed(0)}</span>
                </div>
                <input
                  type="range"
                  min={200}
                  max={2500}
                  step={50}
                  value={osState.scroll_speed}
                  onChange={(e) => void handleConfigChange({ scroll_speed: Number(e.target.value) })}
                  className="mt-1 w-full accent-sky-400"
                />
              </div>

              <div>
                <div className="flex justify-between text-slate-300">
                  <span>Pinch Click Threshold</span>
                  <span className="font-mono-num">{osState.pinch_threshold.toFixed(2)}</span>
                </div>
                <input
                  type="range"
                  min={0.15}
                  max={0.45}
                  step={0.01}
                  value={osState.pinch_threshold}
                  onChange={(e) => void handleConfigChange({ pinch_threshold: Number(e.target.value) })}
                  className="mt-1 w-full accent-sky-400"
                />
              </div>
            </div>
          </Card>

          <Card className="lg:col-span-7">
            <h3 className="text-sm font-semibold text-slate-100">
              Registered OS Actions ({osState.registered_actions.length})
            </h3>
            <p className="text-xs text-slate-400">
              Sandboxed action registry (mouse, click, scroll, volume, brightness, media, keyboard, window)
            </p>

            <div className="mt-3 flex flex-wrap gap-1.5">
              {osState.registered_actions.map((act) => (
                <Badge key={act} tone="neutral">
                  {act}
                </Badge>
              ))}
            </div>

            <div className="mt-4 border-t border-[var(--border-subtle)] pt-3">
              <h4 className="text-xs font-semibold text-slate-300">
                Active Gesture-to-Action Mappings ({osState.mappings.length})
              </h4>
              {osState.mappings.length === 0 ? (
                <p className="mt-2 text-xs text-slate-500">
                  No custom gesture-to-OS mappings configured yet.
                </p>
              ) : (
                <div className="mt-2 space-y-1.5 text-xs">
                  {osState.mappings.map((m, i) => (
                    <div
                      key={i}
                      className="flex items-center justify-between rounded bg-slate-950/50 px-3 py-1.5"
                    >
                      <span className="text-slate-200">
                        {m.gesture} ({m.hand}) → <span className="text-sky-300">{m.action}</span>
                      </span>
                      <Badge tone={m.enabled ? 'success' : 'neutral'}>
                        {m.cooldown_sec}s cooldown
                      </Badge>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </Card>
        </div>
      )}
    </div>
  );
};
