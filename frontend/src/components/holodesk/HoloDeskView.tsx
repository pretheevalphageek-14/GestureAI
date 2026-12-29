import React, { useEffect, useRef, useState } from 'react';
import { Camera, Globe2, Layers, Mic, MicOff, Power, RotateCcw, ShieldAlert, Sparkles } from 'lucide-react';
import { apiClient, buildStreamUrl } from '../../api/client';
import type { SystemStatus } from '../../types/system';
import { Button } from '../ui/Primitives';
import { HoloCameraPanel, type CityCameraFeed } from './HoloCameraPanel';
import { HoloCursor } from './HoloCursor';
import { HoloGlobePanel } from './HoloGlobePanel';
import { HoloMonitorPanel } from './HoloMonitorPanel';
import { HoloWindow } from './HoloWindow';
import { useHandTracking } from './useHandTracking';
import {
  DEFAULT_HOLO_WINDOWS,
  bringWindowToFront,
  createInitialGestureMachine,
  stepWindowGestureMachine,
  toggleMaximizeWindow,
  type GestureMachineState,
  type HoloWindowState,
} from './windowManager';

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

  const [windows, setWindows] = useState<HoloWindowState[]>(DEFAULT_HOLO_WINDOWS);
  const [machine, setMachine] = useState<GestureMachineState>(createInitialGestureMachine);
  const [holoState, setHoloState] = useState<'asleep' | 'booting' | 'awake'>('asleep');
  const [micState, setMicState] = useState<{ enabled: boolean; mic_status: string; last_error: string | null }>({
    enabled: false,
    mic_status: 'DISABLED',
    last_error: null,
  });
  const [cameras, setCameras] = useState<CityCameraFeed[]>([]);

  const openCityCameraWindow = (city: string) => {
    const id = `win-cam-${city.toLowerCase()}`;
    setWindows((prev) => {
      if (prev.some((w) => w.id === id)) {
        return bringWindowToFront(prev, id);
      }
      const maxZ = prev.reduce((m, w) => Math.max(m, w.zIndex), 0);
      return [
        ...prev,
        {
          id,
          title: `CAM // ${city.toUpperCase()}`,
          kind: 'camera',
          x: 80 + (prev.length % 3) * 45,
          y: 120 + (prev.length % 3) * 35,
          width: 380,
          height: 270,
          zIndex: maxZ + 1,
          minimized: false,
          maximized: false,
          meta: { city: city.toLowerCase() },
        },
      ];
    });
    setMachine((m) => ({ ...m, activeWindowId: id }));
  };

  const openGlobeWindow = () => {
    const id = 'win-globe';
    setWindows((prev) => {
      if (prev.some((w) => w.id === id)) {
        return bringWindowToFront(prev, id);
      }
      const maxZ = prev.reduce((m, w) => Math.max(m, w.zIndex), 0);
      return [
        ...prev,
        {
          id,
          title: 'GLOBAL TELEMETRY GLOBE',
          kind: 'globe',
          x: 420,
          y: 330,
          width: 400,
          height: 310,
          zIndex: maxZ + 1,
          minimized: false,
          maximized: false,
        },
      ];
    });
    setMachine((m) => ({ ...m, activeWindowId: id }));
  };

  const openMonitorWindow = () => {
    const id = 'win-monitor';
    setWindows((prev) => {
      if (prev.some((w) => w.id === id)) {
        return bringWindowToFront(prev, id);
      }
      const maxZ = prev.reduce((m, w) => Math.max(m, w.zIndex), 0);
      return [
        ...prev,
        {
          id,
          title: 'SYSTEM MONITOR',
          kind: 'monitor',
          x: 40,
          y: 330,
          width: 340,
          height: 270,
          zIndex: maxZ + 1,
          minimized: false,
          maximized: false,
        },
      ];
    });
    setMachine((m) => ({ ...m, activeWindowId: id }));
  };

  useEffect(() => {
    void apiClient
      .getHoloCameras()
      .then((res) => setCameras(res.cameras))
      .catch(() => undefined);
  }, []);

  useEffect(() => {
    const syncHolo = () => {
      void apiClient
        .getHoloDeskState()
        .then((res) => {
          setHoloState(res.holo_state);
          setMicState(res.mic);
          for (const act of res.pending_actions ?? []) {
            if (act.action === 'open_camera' && act.target) {
              openCityCameraWindow(act.target);
            } else if (act.action === 'show_globe') {
              openGlobeWindow();
            } else if (act.action === 'close_all') {
              setWindows([]);
            }
          }
        })
        .catch(() => undefined);
    };
    syncHolo();
    const t = window.setInterval(syncHolo, 700);
    return () => window.clearInterval(t);
  }, []);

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

  // Drive holographic window manipulation via gesture state machine
  useEffect(() => {
    const rect = containerRef.current?.getBoundingClientRect();
    const cw = rect?.width || 1280;
    const ch = rect?.height || 720;

    setWindows((prevWins) => {
      let nextWins = prevWins;
      setMachine((prevMachine) => {
        const res = stepWindowGestureMachine(prevWins, prevMachine, {
          nowMs: Date.now(),
          leftCursor: handState.leftCursor,
          rightCursor: handState.rightCursor,
          leftPinch: Boolean(handState.frame?.left_hand?.pinch),
          rightPinch: Boolean(handState.frame?.right_hand?.pinch),
          gesture: handState.frame?.gesture ?? 'none',
          trackingLost: handState.trackingLost,
          containerWidth: cw,
          containerHeight: ch,
        });
        nextWins = res.windows;
        return res.machine;
      });
      return nextWins;
    });
  }, [
    handState.frame?.sequence,
    handState.leftCursor,
    handState.rightCursor,
    handState.trackingLost,
  ]);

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

  const handleSelectWindow = (id: string) => {
    setWindows((prev) => bringWindowToFront(prev, id));
    setMachine((m) => ({ ...m, activeWindowId: id }));
  };

  const handleCloseWindow = (id: string) => {
    setWindows((prev) => prev.filter((w) => w.id !== id));
  };

  const handleMinimizeWindow = (id: string) => {
    setWindows((prev) => prev.map((w) => (w.id === id ? { ...w, minimized: true } : w)));
  };

  const handleToggleMaximize = (id: string) => {
    const rect = containerRef.current?.getBoundingClientRect();
    setWindows((prev) =>
      toggleMaximizeWindow(prev, id, rect?.width || 1280, rect?.height || 720)
    );
  };

  const handleResetLayout = () => {
    setWindows(DEFAULT_HOLO_WINDOWS);
    setMachine(createInitialGestureMachine());
  };

  return (
    <div
      ref={containerRef}
      className="relative h-[calc(100vh-7.5rem)] w-full overflow-hidden rounded-xl border border-cyan-500/35 bg-slate-950 shadow-[0_0_45px_rgba(6,182,212,0.14)]"
    >
      {/* Full-screen live camera background */}
      {isRunning ? (
        <img
          src={buildStreamUrl(streamKey)}
          alt="Holo Desk Camera Feed"
          className="h-full w-full object-cover opacity-80"
        />
      ) : (
        <div className="flex h-full w-full flex-col items-center justify-center bg-[radial-gradient(circle_at_center,rgba(8,145,178,0.18),rgba(2,6,23,0.96))] text-center">
          <Sparkles className="mb-3 h-10 w-10 text-cyan-400" />
          <h2 className="font-mono text-lg font-semibold uppercase tracking-[0.25em] text-cyan-200">
            J.A.R.V.I.S. HOLO DESK
          </h2>
          <p className="mt-1 max-w-md text-xs text-cyan-100/70">
            1-Hand Pinch: Drag · 2-Hand Pinch: Resize · Swipe: Close. OS mouse control is disabled.
          </p>
          <Button variant="primary" onClick={() => void handleStartCamera()} className="mt-4">
            <Camera className="h-4 w-4" /> Initialize Holo Desk Feed
          </Button>
        </div>
      )}

      {/* Subtle holographic grid */}
      <div className="pointer-events-none absolute inset-0 bg-[linear-gradient(rgba(34,211,238,0.035)_1px,transparent_1px),linear-gradient(90deg,rgba(34,211,238,0.035)_1px,transparent_1px)] bg-[size:36px_36px]" />

      {/* Top HUD */}
      <div className="absolute left-4 right-4 top-3 z-30 flex flex-wrap items-center justify-between gap-2 rounded-lg border border-cyan-400/30 bg-slate-950/75 px-4 py-2 backdrop-blur-md">
        <div className="flex flex-wrap items-center gap-2.5">
          <span className="font-mono text-xs font-semibold uppercase tracking-widest text-cyan-300">
            HOLO DESK
          </span>
          <span className="rounded border border-cyan-500/30 bg-cyan-500/10 px-2 py-0.5 font-mono text-[10px] text-cyan-200">
            WS: {handState.connectionStatus.toUpperCase()}
          </span>
          <span className="rounded border border-sky-500/30 bg-sky-500/10 px-2 py-0.5 font-mono text-[10px] text-sky-200">
            STATE: {machine.phase}
          </span>
          <span className="rounded border border-emerald-500/30 bg-emerald-500/10 px-2 py-0.5 font-mono text-[10px] text-emerald-200">
            OS MOUSE: DISABLED
          </span>
          <span className="rounded border border-amber-500/30 bg-amber-500/10 px-2 py-0.5 font-mono text-[10px] text-amber-200">
            {holoState.toUpperCase()} · MIC: {micState.mic_status}
          </span>
        </div>

        <div className="flex items-center gap-2">
          <Button
            variant={micState.enabled ? 'primary' : 'secondary'}
            onClick={() =>
              void apiClient
                .setHoloDeskMic(!micState.enabled)
                .then((res) => {
                  setMicState(res.mic);
                  setHoloState(res.holo_state);
                })
                .catch(() => undefined)
            }
            className="text-xs"
          >
            {micState.enabled ? <Mic className="h-3.5 w-3.5" /> : <MicOff className="h-3.5 w-3.5" />}
            {micState.enabled ? 'Mic On' : 'Mic Off'}
          </Button>
          <Button
            variant="secondary"
            onClick={() =>
              void (holoState === 'asleep' ? apiClient.wakeHoloDesk() : apiClient.sleepHoloDesk())
                .then((res) => setHoloState(res.holo_state))
            }
            className="text-xs"
          >
            {holoState === 'asleep' ? 'Wake' : 'Sleep'}
          </Button>
          <Button variant="secondary" onClick={handleResetLayout} className="text-xs">
            <RotateCcw className="h-3.5 w-3.5" /> Reset Windows
          </Button>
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
        <div className="absolute left-4 top-16 z-30 rounded border border-rose-500/40 bg-rose-950/80 px-3 py-1.5 text-xs text-rose-200">
          {error}
        </div>
      )}

      {holoState === 'booting' && (
        <div className="pointer-events-none absolute inset-0 z-40 flex flex-col items-center justify-center bg-slate-950/75 backdrop-blur-sm">
          <div className="h-24 w-24 animate-ping rounded-full border-2 border-cyan-400/70" />
          <p className="mt-4 font-mono text-sm uppercase tracking-[0.35em] text-cyan-200">
            INITIALIZING HOLO DESK...
          </p>
        </div>
      )}

      {/* Floating Holographic Windows */}
      {windows.map((win) => (
        <HoloWindow
          key={win.id}
          win={win}
          isSelected={machine.activeWindowId === win.id}
          onSelect={handleSelectWindow}
          onClose={handleCloseWindow}
          onMinimize={handleMinimizeWindow}
          onToggleMaximize={handleToggleMaximize}
        >
          {win.kind === 'telemetry' && (
            <div className="space-y-2 font-mono text-[11px]">
              <div className="flex justify-between">
                <span className="text-cyan-300/70">FPS</span>
                <span className="text-cyan-100">{status.fps.toFixed(1)}</span>
              </div>
              <div className="flex justify-between">
                <span className="text-cyan-300/70">LATENCY</span>
                <span className="text-cyan-100">{status.latency_ms.toFixed(1)} ms</span>
              </div>
              <div className="flex justify-between">
                <span className="text-cyan-300/70">HANDS</span>
                <span className="text-cyan-100">{handState.frame?.hands.length ?? 0}</span>
              </div>
              <div className="flex justify-between">
                <span className="text-cyan-300/70">TRACKING</span>
                <span className="text-cyan-100">{handState.frame?.tracking_status ?? 'STOPPED'}</span>
              </div>
            </div>
          )}
          {win.kind === 'gestures' && (
            <div className="space-y-2 font-mono text-[11px]">
              <div>1-Hand Pinch: <span className="text-cyan-300">Grab & Drag Window</span></div>
              <div>2-Hand Pinch: <span className="text-cyan-300">Resize Selected Window</span></div>
              <div>Swipe Left/Right: <span className="text-cyan-300">Close Selected Window</span></div>
              <div className="border-t border-cyan-500/20 pt-2 text-cyan-200/80">
                Active Gesture: <span className="text-amber-300">{handState.frame?.gesture ?? 'none'}</span>
              </div>
            </div>
          )}
          {win.kind === 'notes' && (
            <div className="space-y-1.5 font-mono text-[11px] text-cyan-100/85">
              <div>Last Action: {machine.lastAction}</div>
              <div>Open Windows: {windows.filter((w) => !w.minimized).length}</div>
              <div>Sequence: #{handState.frame?.sequence ?? 0}</div>
            </div>
          )}
          {win.kind === 'camera' && (
            <HoloCameraPanel
              city={String(win.meta?.city ?? 'istanbul')}
              camera={
                cameras.find((c) => c.city === String(win.meta?.city ?? '').toLowerCase()) ?? null
              }
              onSaveEmbedUrl={async (city, embedUrl) => {
                const updated = cameras.map((c) =>
                  c.city === city ? { ...c, embed_url: embedUrl, enabled: true } : c
                );
                await apiClient.updateHoloCameras(updated.map((c) => ({ ...c })));
                setCameras(updated);
              }}
            />
          )}
          {win.kind === 'globe' && (
            <HoloGlobePanel cameras={cameras} onSelectCity={openCityCameraWindow} />
          )}
          {win.kind === 'monitor' && (
            <HoloMonitorPanel wsStatus={handState.connectionStatus} />
          )}
        </HoloWindow>
      ))}

      {/* Bottom Dock */}
      <div className="absolute bottom-3 left-1/2 z-30 flex -translate-x-1/2 items-center gap-2 rounded-full border border-cyan-400/30 bg-slate-950/80 px-4 py-1.5 backdrop-blur-md">
        <Layers className="h-3.5 w-3.5 text-cyan-300" />
        <button
          type="button"
          onClick={openMonitorWindow}
          className="rounded-full border border-cyan-400/40 bg-cyan-500/15 px-2.5 py-0.5 font-mono text-[10px] text-cyan-200 hover:bg-cyan-500/30"
        >
          Sys Monitor
        </button>
        <button
          type="button"
          onClick={openGlobeWindow}
          className="inline-flex items-center gap-1 rounded-full border border-cyan-400/40 bg-cyan-500/15 px-2.5 py-0.5 font-mono text-[10px] text-cyan-200 hover:bg-cyan-500/30"
        >
          <Globe2 className="h-3 w-3" /> Globe
        </button>
        {['istanbul', 'helsinki', 'tokyo'].map((city) => (
          <button
            key={city}
            type="button"
            onClick={() => openCityCameraWindow(city)}
            className="rounded-full border border-sky-400/30 bg-sky-500/10 px-2 py-0.5 font-mono text-[10px] uppercase text-sky-200 hover:bg-sky-500/25"
          >
            +{city}
          </button>
        ))}
        {windows.map((w) => (
          <button
            key={w.id}
            type="button"
            onClick={() => handleSelectWindow(w.id)}
            className={`rounded-full px-2.5 py-0.5 font-mono text-[10px] uppercase tracking-wider transition ${
              w.minimized
                ? 'border border-cyan-500/20 text-cyan-300/60 hover:text-cyan-100'
                : machine.activeWindowId === w.id
                  ? 'border border-cyan-300 bg-cyan-500/25 text-cyan-100'
                  : 'border border-cyan-500/30 bg-cyan-950/40 text-cyan-200'
            }`}
          >
            {w.title}
          </button>
        ))}
      </div>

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
