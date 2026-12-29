import type { CursorPoint } from './types';

export type HoloWindowKind =
  | 'telemetry'
  | 'gestures'
  | 'notes'
  | 'camera'
  | 'globe'
  | 'monitor';

export interface HoloWindowState {
  id: string;
  title: string;
  kind: HoloWindowKind;
  x: number;
  y: number;
  width: number;
  height: number;
  zIndex: number;
  minimized: boolean;
  maximized: boolean;
  prevBounds?: { x: number; y: number; width: number; height: number };
  meta?: Record<string, unknown>;
}

export type GestureInteractionPhase = 'IDLE' | 'DRAGGING' | 'RESIZING' | 'COOLDOWN';

export interface GestureMachineState {
  phase: GestureInteractionPhase;
  activeWindowId: string | null;
  dragOffset: CursorPoint | null;
  resizeStartDist: number | null;
  resizeStartSize: { width: number; height: number } | null;
  cooldownUntilMs: number;
  lastAction: string;
}

export const DEFAULT_HOLO_WINDOWS: HoloWindowState[] = [
  {
    id: 'win-telemetry',
    title: 'CORE TELEMETRY',
    kind: 'telemetry',
    x: 40,
    y: 84,
    width: 340,
    height: 230,
    zIndex: 1,
    minimized: false,
    maximized: false,
  },
  {
    id: 'win-gestures',
    title: 'GESTURE MATRIX',
    kind: 'gestures',
    x: 400,
    y: 84,
    width: 350,
    height: 230,
    zIndex: 2,
    minimized: false,
    maximized: false,
  },
  {
    id: 'win-notes',
    title: 'TACTICAL LOG',
    kind: 'notes',
    x: 770,
    y: 84,
    width: 340,
    height: 230,
    zIndex: 3,
    minimized: false,
    maximized: false,
  },
];

function clamp(v: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, v));
}

export function createInitialGestureMachine(): GestureMachineState {
  return {
    phase: 'IDLE',
    activeWindowId: 'win-notes',
    dragOffset: null,
    resizeStartDist: null,
    resizeStartSize: null,
    cooldownUntilMs: 0,
    lastAction: 'ready',
  };
}

export function bringWindowToFront(
  windows: HoloWindowState[],
  id: string
): HoloWindowState[] {
  const maxZ = windows.reduce((m, w) => Math.max(m, w.zIndex), 0);
  return windows.map((w) => (w.id === id ? { ...w, zIndex: maxZ + 1, minimized: false } : w));
}

export function hitTestWindow(
  windows: HoloWindowState[],
  point: CursorPoint
): HoloWindowState | null {
  const visible = windows
    .filter((w) => !w.minimized)
    .sort((a, b) => b.zIndex - a.zIndex);
  for (const w of visible) {
    if (
      point.x >= w.x &&
      point.x <= w.x + w.width &&
      point.y >= w.y &&
      point.y <= w.y + w.height
    ) {
      return w;
    }
  }
  return null;
}

export function toggleMaximizeWindow(
  windows: HoloWindowState[],
  id: string,
  containerW: number,
  containerH: number
): HoloWindowState[] {
  return windows.map((w) => {
    if (w.id !== id) return w;
    if (w.maximized && w.prevBounds) {
      return { ...w, ...w.prevBounds, maximized: false, prevBounds: undefined };
    }
    return {
      ...w,
      prevBounds: { x: w.x, y: w.y, width: w.width, height: w.height },
      x: 20,
      y: 72,
      width: Math.max(320, containerW - 40),
      height: Math.max(240, containerH - 130),
      maximized: true,
      minimized: false,
    };
  });
}

export interface GestureStepInput {
  nowMs: number;
  leftCursor: CursorPoint | null;
  rightCursor: CursorPoint | null;
  leftPinch: boolean;
  rightPinch: boolean;
  gesture: string;
  trackingLost: boolean;
  containerWidth: number;
  containerHeight: number;
}

/**
 * Pure deterministic gesture state machine for Holo Desk window manipulation:
 * - Two-hand pinch: resize selected window (priority over one-hand drag)
 * - One-hand pinch: drag hit-tested window
 * - Swipe (outside drag/resize and cooldown): close selected window
 * - Tracking loss: safely abort active drag/resize without corrupting bounds
 */
export function stepWindowGestureMachine(
  windows: HoloWindowState[],
  machine: GestureMachineState,
  input: GestureStepInput
): { windows: HoloWindowState[]; machine: GestureMachineState } {
  if (input.trackingLost) {
    if (machine.phase === 'DRAGGING' || machine.phase === 'RESIZING') {
      return {
        windows,
        machine: {
          ...machine,
          phase: 'IDLE',
          dragOffset: null,
          resizeStartDist: null,
          resizeStartSize: null,
          lastAction: 'tracking_lost_abort',
        },
      };
    }
    return { windows, machine };
  }

  const twoHandPinch =
    input.leftPinch && input.rightPinch && input.leftCursor && input.rightCursor;

  // Priority 1: Two-hand pinch -> Resize selected window
  if (twoHandPinch && input.leftCursor && input.rightCursor) {
    const dist = Math.hypot(
      input.rightCursor.x - input.leftCursor.x,
      input.rightCursor.y - input.leftCursor.y
    );
    const targetId =
      machine.activeWindowId ??
      windows.filter((w) => !w.minimized).sort((a, b) => b.zIndex - a.zIndex)[0]?.id ??
      null;
    const target = windows.find((w) => w.id === targetId && !w.minimized);
    if (!target) return { windows, machine };

    if (machine.phase !== 'RESIZING' || machine.resizeStartDist === null || !machine.resizeStartSize) {
      return {
        windows: bringWindowToFront(windows, target.id),
        machine: {
          phase: 'RESIZING',
          activeWindowId: target.id,
          dragOffset: null,
          resizeStartDist: Math.max(20, dist),
          resizeStartSize: { width: target.width, height: target.height },
          cooldownUntilMs: machine.cooldownUntilMs,
          lastAction: 'resize_start',
        },
      };
    }

    const scale = clamp(dist / machine.resizeStartDist, 0.5, 2.2);
    const newW = clamp(
      Math.round(machine.resizeStartSize.width * scale),
      260,
      Math.max(320, input.containerWidth - 40)
    );
    const newH = clamp(
      Math.round(machine.resizeStartSize.height * scale),
      180,
      Math.max(240, input.containerHeight - 100)
    );

    return {
      windows: windows.map((w) =>
        w.id === target.id ? { ...w, width: newW, height: newH, maximized: false } : w
      ),
      machine: { ...machine, lastAction: 'resizing' },
    };
  }

  // Priority 2: One-hand pinch -> Drag window
  const onePinchCursor = input.rightPinch
    ? input.rightCursor
    : input.leftPinch
      ? input.leftCursor
      : null;

  if (onePinchCursor) {
    if (machine.phase === 'RESIZING') {
      // Transition cleanly out of resize without jumping
      return {
        windows,
        machine: {
          ...machine,
          phase: 'COOLDOWN',
          resizeStartDist: null,
          resizeStartSize: null,
          cooldownUntilMs: input.nowMs + 350,
          lastAction: 'resize_release',
        },
      };
    }

    if (machine.phase !== 'DRAGGING') {
      const hit = hitTestWindow(windows, onePinchCursor);
      if (!hit) {
        return { windows, machine };
      }
      return {
        windows: bringWindowToFront(windows, hit.id),
        machine: {
          phase: 'DRAGGING',
          activeWindowId: hit.id,
          dragOffset: { x: onePinchCursor.x - hit.x, y: onePinchCursor.y - hit.y },
          resizeStartDist: null,
          resizeStartSize: null,
          cooldownUntilMs: machine.cooldownUntilMs,
          lastAction: `drag_start:${hit.id}`,
        },
      };
    }

    if (machine.activeWindowId && machine.dragOffset) {
      const activeId = machine.activeWindowId;
      const offset = machine.dragOffset;
      return {
        windows: windows.map((w) => {
          if (w.id !== activeId) return w;
          const nx = clamp(onePinchCursor.x - offset.x, 8, Math.max(8, input.containerWidth - w.width - 8));
          const ny = clamp(onePinchCursor.y - offset.y, 64, Math.max(64, input.containerHeight - w.height - 56));
          return { ...w, x: Math.round(nx), y: Math.round(ny), maximized: false };
        }),
        machine: { ...machine, lastAction: 'dragging' },
      };
    }
  }

  // Release drag/resize if pinch ended
  if (machine.phase === 'DRAGGING' || machine.phase === 'RESIZING') {
    return {
      windows,
      machine: {
        ...machine,
        phase: 'COOLDOWN',
        dragOffset: null,
        resizeStartDist: null,
        resizeStartSize: null,
        cooldownUntilMs: input.nowMs + 300,
        lastAction: 'released',
      },
    };
  }

  if (input.nowMs < machine.cooldownUntilMs) {
    return { windows, machine };
  }

  // Priority 3: Swipe -> Close selected window (with strict 900ms cooldown)
  if (
    (input.gesture === 'swipe_left' || input.gesture === 'swipe_right') &&
    machine.activeWindowId
  ) {
    const exists = windows.some((w) => w.id === machine.activeWindowId && !w.minimized);
    if (exists) {
      const remaining = windows.filter((w) => w.id !== machine.activeWindowId);
      const nextTop = remaining.filter((w) => !w.minimized).sort((a, b) => b.zIndex - a.zIndex)[0];
      return {
        windows: remaining,
        machine: {
          phase: 'COOLDOWN',
          activeWindowId: nextTop?.id ?? null,
          dragOffset: null,
          resizeStartDist: null,
          resizeStartSize: null,
          cooldownUntilMs: input.nowMs + 900,
          lastAction: `swipe_closed:${machine.activeWindowId}`,
        },
      };
    }
  }

  if (machine.phase === 'COOLDOWN') {
    return {
      windows,
      machine: { ...machine, phase: 'IDLE' },
    };
  }

  return { windows, machine };
}
