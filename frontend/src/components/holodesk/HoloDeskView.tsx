import React, { useEffect, useRef, useState } from 'react';
import { Camera, Power, ShieldAlert, Sparkles } from 'lucide-react';
import { apiClient, buildStreamUrl } from '../../api/client';
import type { SystemStatus } from '../../types/system';
import { Button } from '../ui/Primitives';
import { HoloCursor } from './HoloCursor';
import { useHandTracking } from './useHandTracking';

interface HoloDeskViewProps {
  status: SystemStatus;
  onRefreshSystem: () => Promise<void>;
  onEmergencyStop: () => Promise<void>;
}

export const HoloDeskView: React.FC<HoloDeskViewProps> = ({
  status,
  onRefreshSystem,
  onEmergencyStop,
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const [streamKey, setStreamKey] = useState(0);
  const [error, setError] = useState<string | null>(null);

  const isRunning = status.camera_status === 'RUNNING';

  useEffect(() => {
    if (status.active_mode !== 'holo_desk') {
      void apiClient
        .setMode('holo_desk')
        .then(() => onRefreshSystem())
        .catch(() => undefined);
    }
  }, [status.active_mode, onRefreshSystem]);

  const handState = useHandTracking({
    enabled: true,
    containerRef,
    objectFit: 'cover',
    smoothingAlpha: 0.38,
  });

  const handleStartCamera = async () => {
    setError(null);
    try {
      await apiClient.startLive(status.camera_index ?? 0, 'holo_desk');
      setStreamKey((k) => k + 1);
      await onRefreshSystem();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to start Holo Desk camera');
    }
  };

  const handleStopCamera = async () => {
    setError(null);
    try {
      await apiClient.stopLive();
      await onRefreshSystem();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to stop camera');
    }
  };

  return (
    <div
      ref={containerRef}
      className="relative h-[calc(100vh-7.5rem)] w-full overflow-hidden rounded-xl border border-cyan-500/30 bg-slate-950 shadow-[0_0_40px_rgba(6,182,212,0.12)]"
    >
      {/* Full-screen live camera background */}
      {isRunning ? (
        <img
          src={buildStreamUrl(streamKey)}
          alt="Holo Desk Camera Feed"
          className="h-full w-full object-cover opacity-85"
        />
      ) : (
        <div className="flex h-full w-full flex-col items-center justify-center bg-[radial-gradient(circle_at_center,rgba(8,145,178,0.18),rgba(2,6,23,0.96))] text-center">
          <Sparkles className="mb-3 h-10 w-10 text-cyan-400" />
          <h2 className="font-mono text-lg font-semibold uppercase tracking-[0.25em] text-cyan-200">
            J.A.R.V.I.S. HOLO DESK
          </h2>
          <p className="mt-1 max-w-md text-xs text-cyan-100/70">
            OS mouse control is disabled while Holo Desk is active. Start the camera to project
            real-time dual-hand holographic cursors.
          </p>
          <Button variant="primary" onClick={() => void handleStartCamera()} className="mt-4">
            <Camera className="h-4 w-4" /> Initialize Holo Desk Feed
          </Button>
        </div>
      )}

      {/* Subtle holographic grid overlay */}
      <div className="pointer-events-none absolute inset-0 bg-[linear-gradient(rgba(34,211,238,0.03)_1px,transparent_1px),linear-gradient(90deg,rgba(34,211,238,0.03)_1px,transparent_1px)] bg-[size:36px_36px]" />

      {/* Top HUD bar */}
      <div className="absolute left-4 right-4 top-4 z-30 flex flex-wrap items-center justify-between gap-2 rounded-lg border border-cyan-400/30 bg-slate-950/75 px-4 py-2 backdrop-blur-md">
        <div className="flex items-center gap-3">
          <span className="font-mono text-xs font-semibold uppercase tracking-widest text-cyan-300">
            HOLO DESK // VISUAL CURSOR ONLY
          </span>
          <span className="rounded border border-cyan-500/30 bg-cyan-500/10 px-2 py-0.5 font-mono text-[10px] text-cyan-200">
            WS: {handState.connectionStatus.toUpperCase()}
          </span>
          <span className="rounded border border-sky-500/30 bg-sky-500/10 px-2 py-0.5 font-mono text-[10px] text-sky-200">
            TRACKING: {handState.frame?.tracking_status ?? 'STOPPED'}
          </span>
          <span className="rounded border border-emerald-500/30 bg-emerald-500/10 px-2 py-0.5 font-mono text-[10px] text-emerald-200">
            OS MOUSE: DISABLED
          </span>
        </div>

        <div className="flex items-center gap-2">
          {isRunning ? (
            <Button variant="secondary" onClick={() => void handleStopCamera()} className="text-xs">
              <Power className="h-3.5 w-3.5" /> Stop Feed
            </Button>
          ) : (
            <Button variant="primary" onClick={() => void handleStartCamera()} className="text-xs">
              <Camera className="h-3.5 w-3.5" /> Start Feed
            </Button>
          )}
          <Button variant="danger" onClick={() => void onEmergencyStop()} className="text-xs">
            <ShieldAlert className="h-3.5 w-3.5" /> E-STOP
          </Button>
        </div>
      </div>

      {error && (
        <div className="absolute left-4 top-20 z-30 rounded border border-rose-500/40 bg-rose-950/80 px-3 py-1.5 text-xs text-rose-200">
          {error}
        </div>
      )}

      {/* Dual-hand fingertip holographic cursors */}
      <HoloCursor
        point={handState.leftCursor}
        pinch={Boolean(handState.frame?.left_hand?.pinch)}
        label="L"
        accent="blue"
      />
      <HoloCursor
        point={handState.rightCursor}
        pinch={Boolean(handState.frame?.right_hand?.pinch)}
        label="R"
        accent="cyan"
      />
    </div>
  );
};
