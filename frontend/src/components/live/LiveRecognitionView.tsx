import React, { useEffect, useState } from 'react';
import {
  Camera,
  Hand,
  Layers,
  Pause,
  Play,
  RefreshCw,
  Square,
  VideoOff,
} from 'lucide-react';
import { apiClient, buildStreamUrl } from '../../api/client';
import type { HandSummary, RecognitionMode, SystemStatus } from '../../types/system';
import { Badge, Button, Card, ErrorBanner } from '../ui/Primitives';

interface LiveRecognitionViewProps {
  status: SystemStatus;
  onRefresh: () => Promise<void>;
}

const MODES: { id: RecognitionMode; label: string }[] = [
  { id: 'recognition', label: 'Standard Recognition' },
  { id: 'studio', label: 'Custom Studio' },
  { id: 'isl', label: 'ISL Sign Mode' },
  { id: 'gesture_os', label: 'Gesture OS' },
];

function HandTelemetryCard({ label, hand }: { label: string; hand: HandSummary }) {
  const confPct = Math.round((hand.confidence || 0) * 100);
  return (
    <Card>
      <div className="flex items-center justify-between">
        <div className="flex items-center gap-2">
          <Hand className="h-4 w-4 text-sky-400" />
          <h3 className="text-sm font-semibold text-slate-100">{label}</h3>
        </div>
        <Badge tone={hand.detected ? 'success' : 'neutral'}>
          {hand.detected ? 'DETECTED' : 'NOT VISIBLE'}
        </Badge>
      </div>

      <div className="mt-3 flex items-baseline justify-between">
        <div>
          <p className="text-lg font-semibold text-slate-50">
            {hand.gesture === 'none' ? 'Idle' : hand.gesture}
          </p>
          <p className="text-[11px] text-slate-400">
            Type: <span className="text-slate-300">{hand.gesture_type ?? 'none'}</span> · Palm:{' '}
            <span className="text-slate-300">{hand.palm_facing ?? 'unknown'}</span>
          </p>
        </div>
        <span className="font-mono-num text-sm font-semibold text-sky-300">
          {hand.detected ? `${confPct}%` : '—'}
        </span>
      </div>

      <div className="mt-2.5 h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
        <div
          className="h-full rounded-full bg-sky-400 transition-all duration-150"
          style={{ width: `${hand.detected ? confPct : 0}%` }}
        />
      </div>

      <div className="mt-3 grid grid-cols-3 gap-2 text-xs">
        <div className="rounded-md bg-slate-950/60 px-2.5 py-1.5">
          <span className="block text-[10px] text-slate-500">FINGERS</span>
          <span className="font-mono-num font-semibold text-slate-200">{hand.finger_count}</span>
        </div>
        <div className="rounded-md bg-slate-950/60 px-2.5 py-1.5">
          <span className="block text-[10px] text-slate-500">STATIC</span>
          <span className="truncate block font-medium text-slate-200">
            {hand.static_gesture ?? 'none'}
          </span>
        </div>
        <div className="rounded-md bg-slate-950/60 px-2.5 py-1.5">
          <span className="block text-[10px] text-slate-500">DYNAMIC</span>
          <span className="truncate block font-medium text-slate-200">
            {hand.dynamic_gesture ?? 'none'}
          </span>
        </div>
      </div>
    </Card>
  );
}

export const LiveRecognitionView: React.FC<LiveRecognitionViewProps> = ({ status, onRefresh }) => {
  const [cameras, setCameras] = useState<number[]>([0]);
  const [selectedCamera, setSelectedCamera] = useState<number>(status.camera_index ?? 0);
  const [busy, setBusy] = useState(false);
  const [actionError, setActionError] = useState<string | null>(null);
  const [streamKey, setStreamKey] = useState<number>(0);

  const isRunning =
    status.camera_status === 'RUNNING' ||
    status.camera_status === 'STARTING' ||
    status.camera_status === 'PAUSED';
  const isPaused = status.camera_status === 'PAUSED' || Boolean(status.live_paused);

  const loadCameras = async () => {
    try {
      const res = await apiClient.listCameras();
      if (res.cameras.length > 0) {
        setCameras(res.cameras);
        if (!res.cameras.includes(selectedCamera)) {
          setSelectedCamera(res.cameras[0]);
        }
      }
    } catch {
      // Keep default camera index 0 if probe is unavailable
    }
  };

  useEffect(() => {
    void loadCameras();
  }, []);

  const handleStart = async () => {
    setBusy(true);
    setActionError(null);
    try {
      await apiClient.startLive(selectedCamera, status.active_mode as RecognitionMode);
      setStreamKey((k) => k + 1);
      await onRefresh();
    } catch (err) {
      setActionError(err instanceof Error ? err.message : 'Failed to start live recognition');
    } finally {
      setBusy(false);
    }
  };

  const handleStop = async () => {
    setBusy(true);
    setActionError(null);
    try {
      await apiClient.stopLive();
      await onRefresh();
    } catch (err) {
      setActionError(err instanceof Error ? err.message : 'Failed to stop live recognition');
    } finally {
      setBusy(false);
    }
  };

  const handleTogglePause = async () => {
    setBusy(true);
    setActionError(null);
    try {
      await apiClient.pauseLive(!isPaused);
      await onRefresh();
    } catch (err) {
      setActionError(err instanceof Error ? err.message : 'Failed to toggle preview pause');
    } finally {
      setBusy(false);
    }
  };

  const handleModeChange = async (mode: RecognitionMode) => {
    setActionError(null);
    try {
      await apiClient.setMode(mode);
      await onRefresh();
    } catch (err) {
      setActionError(err instanceof Error ? err.message : 'Failed to switch recognition mode');
    }
  };

  return (
    <div className="space-y-5">
      {(actionError || status.camera_error) && (
        <ErrorBanner
          message={actionError ?? `Camera Error: ${status.camera_error}`}
          onRetry={handleStart}
        />
      )}

      {/* Control Toolbar */}
      <Card>
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="flex flex-wrap items-center gap-3">
            <div className="flex items-center gap-2">
              <Camera className="h-4 w-4 text-sky-400" />
              <select
                aria-label="Camera selection"
                value={selectedCamera}
                disabled={isRunning}
                onChange={(e) => setSelectedCamera(Number(e.target.value))}
                className="rounded-lg border border-[var(--border-subtle)] bg-slate-950 px-2.5 py-1.5 text-xs text-slate-200 disabled:opacity-50"
              >
                {cameras.map((idx) => (
                  <option key={idx} value={idx}>
                    Camera {idx}
                  </option>
                ))}
              </select>
              <Button
                variant="secondary"
                disabled={isRunning}
                onClick={() => void loadCameras()}
                className="px-2 py-1.5 text-xs"
              >
                <RefreshCw className="h-3.5 w-3.5" />
              </Button>
            </div>

            <select
              aria-label="Recognition mode"
              value={status.active_mode}
              onChange={(e) => void handleModeChange(e.target.value as RecognitionMode)}
              className="rounded-lg border border-[var(--border-subtle)] bg-slate-950 px-2.5 py-1.5 text-xs text-slate-200"
            >
              {MODES.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.label}
                </option>
              ))}
            </select>
          </div>

          <div className="flex items-center gap-2">
            {!isRunning ? (
              <Button variant="primary" disabled={busy} onClick={() => void handleStart()}>
                <Play className="h-3.5 w-3.5" />
                Start Recognition
              </Button>
            ) : (
              <>
                <Button variant="secondary" disabled={busy} onClick={() => void handleTogglePause()}>
                  {isPaused ? <Play className="h-3.5 w-3.5" /> : <Pause className="h-3.5 w-3.5" />}
                  {isPaused ? 'Resume Preview' : 'Pause Preview'}
                </Button>
                <Button variant="danger" disabled={busy} onClick={() => void handleStop()}>
                  <Square className="h-3.5 w-3.5" />
                  Stop
                </Button>
              </>
            )}
          </div>
        </div>
      </Card>

      {/* Main Split: Webcam Stream + Dual-Hand Telemetry */}
      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        <div className="lg:col-span-7">
          <Card className="overflow-hidden p-0">
            <div className="flex items-center justify-between border-b border-[var(--border-subtle)] px-4 py-2.5">
              <span className="text-xs font-semibold text-slate-200">
                Live Webcam &amp; Landmark Overlay
              </span>
              <div className="flex items-center gap-2 font-mono-num text-xs">
                <Badge tone={status.camera_status === 'RUNNING' ? 'success' : 'neutral'}>
                  {status.camera_status}
                </Badge>
                <Badge tone="info">{status.fps.toFixed(1)} FPS</Badge>
                <Badge tone="neutral">{status.latency_ms.toFixed(1)} ms</Badge>
              </div>
            </div>

            <div className="relative flex aspect-video items-center justify-center bg-slate-950">
              {status.camera_status === 'RUNNING' ? (
                <img
                  key={streamKey}
                  src={buildStreamUrl(streamKey)}
                  alt="GestureAI live webcam feed"
                  className="h-full w-full object-contain"
                />
              ) : (
                <div className="flex flex-col items-center gap-2 px-6 text-center">
                  <VideoOff className="h-8 w-8 text-slate-600" />
                  <p className="text-sm font-medium text-slate-300">
                    {isPaused ? 'Preview Paused' : 'Camera Stream Idle'}
                  </p>
                  <p className="text-xs text-slate-500">
                    {isPaused
                      ? 'Click Resume Preview to continue streaming hand landmarks.'
                      : 'Click Start Recognition to open the webcam and track both hands.'}
                  </p>
                </div>
              )}
            </div>
          </Card>
        </div>

        <div className="space-y-4 lg:col-span-5">
          <HandTelemetryCard label="Left Hand" hand={status.left_hand} />
          <HandTelemetryCard label="Right Hand" hand={status.right_hand} />

          <Card>
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2">
                <Layers className="h-4 w-4 text-indigo-400" />
                <h3 className="text-sm font-semibold text-slate-100">Two-Hand Combined Gesture</h3>
              </div>
              <Badge tone={status.combined_gesture?.detected ? 'info' : 'neutral'}>
                {status.combined_gesture?.detected ? 'COMBINED' : 'INDEPENDENT'}
              </Badge>
            </div>
            <div className="mt-2.5 flex items-baseline justify-between">
              <span className="text-base font-semibold text-slate-100">
                {status.combined_gesture?.detected
                  ? status.combined_gesture.name
                  : 'No combined gesture active'}
              </span>
              <span className="font-mono-num text-xs text-slate-400">
                {status.combined_gesture?.detected
                  ? `${Math.round(status.combined_gesture.confidence * 100)}%`
                  : '—'}
              </span>
            </div>
          </Card>
        </div>
      </div>
    </div>
  );
};
