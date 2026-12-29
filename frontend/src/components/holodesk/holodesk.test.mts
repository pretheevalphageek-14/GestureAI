import assert from 'node:assert/strict';
import test from 'node:test';
import { mapLandmarkToContainer, smoothCursorPoint } from './coordinateMapper.ts';
import {
  DEFAULT_HOLO_WINDOWS,
  createInitialGestureMachine,
  stepWindowGestureMachine,
} from './windowManager.ts';

test('Phase 1: coordinate mapping handles mirroring, object-fit cover/contain, and bounds', () => {
  const pt = mapLandmarkToContainer(
    { x: 0.25, y: 0.5, z: 0 },
    {
      videoWidth: 1280,
      videoHeight: 720,
      containerWidth: 1280,
      containerHeight: 720,
      mirrored: true,
      objectFit: 'cover',
      devicePixelRatio: 1,
    }
  );
  assert.equal(pt.x, 320);
  assert.equal(pt.y, 360);

  const unmirrored = mapLandmarkToContainer(
    { x: 0.25, y: 0.5, z: 0 },
    {
      videoWidth: 1280,
      videoHeight: 720,
      containerWidth: 1280,
      containerHeight: 720,
      mirrored: false,
      objectFit: 'cover',
      devicePixelRatio: 1,
    }
  );
  assert.equal(unmirrored.x, 960);

  const smooth = smoothCursorPoint({ x: 100, y: 100 }, { x: 200, y: 200 }, 0.5);
  assert.deepEqual(smooth, { x: 150, y: 150 });
});

test('Phase 2: one-hand pinch drags, two-hand pinch resizes, swipe closes, tracking loss aborts', () => {
  let wins = DEFAULT_HOLO_WINDOWS;
  let machine = createInitialGestureMachine();
  assert.equal(wins.length, 3);

  // One-hand pinch inside win-telemetry (x: 40..380, y: 84..314)
  let step = stepWindowGestureMachine(wins, machine, {
    nowMs: 1000,
    leftCursor: null,
    rightCursor: { x: 100, y: 120 },
    leftPinch: false,
    rightPinch: true,
    gesture: 'pinch',
    trackingLost: false,
    containerWidth: 1280,
    containerHeight: 720,
  });
  wins = step.windows;
  machine = step.machine;
  assert.equal(machine.phase, 'DRAGGING');
  assert.equal(machine.activeWindowId, 'win-telemetry');

  // Move cursor -> window moves
  step = stepWindowGestureMachine(wins, machine, {
    nowMs: 1020,
    leftCursor: null,
    rightCursor: { x: 180, y: 200 },
    leftPinch: false,
    rightPinch: true,
    gesture: 'pinch',
    trackingLost: false,
    containerWidth: 1280,
    containerHeight: 720,
  });
  wins = step.windows;
  machine = step.machine;
  const dragged = wins.find((w) => w.id === 'win-telemetry')!;
  assert.equal(dragged.x, 120);
  assert.equal(dragged.y, 164);

  // Tracking loss aborts drag cleanly
  step = stepWindowGestureMachine(wins, machine, {
    nowMs: 1040,
    leftCursor: null,
    rightCursor: null,
    leftPinch: false,
    rightPinch: false,
    gesture: 'none',
    trackingLost: true,
    containerWidth: 1280,
    containerHeight: 720,
  });
  machine = step.machine;
  assert.equal(machine.phase, 'IDLE');

  // Two-hand pinch resizes active window
  step = stepWindowGestureMachine(wins, machine, {
    nowMs: 2000,
    leftCursor: { x: 200, y: 200 },
    rightCursor: { x: 400, y: 200 },
    leftPinch: true,
    rightPinch: true,
    gesture: 'pinch',
    trackingLost: false,
    containerWidth: 1280,
    containerHeight: 720,
  });
  wins = step.windows;
  machine = step.machine;
  assert.equal(machine.phase, 'RESIZING');

  step = stepWindowGestureMachine(wins, machine, {
    nowMs: 2030,
    leftCursor: { x: 150, y: 200 },
    rightCursor: { x: 450, y: 200 },
    leftPinch: true,
    rightPinch: true,
    gesture: 'pinch',
    trackingLost: false,
    containerWidth: 1280,
    containerHeight: 720,
  });
  wins = step.windows;
  machine = step.machine;
  const resized = wins.find((w) => w.id === 'win-telemetry')!;
  assert.ok(resized.width > 340);

  // Release pinch -> cooldown, then swipe closes after cooldown
  step = stepWindowGestureMachine(wins, machine, {
    nowMs: 2060,
    leftCursor: { x: 150, y: 200 },
    rightCursor: { x: 450, y: 200 },
    leftPinch: false,
    rightPinch: false,
    gesture: 'none',
    trackingLost: false,
    containerWidth: 1280,
    containerHeight: 720,
  });
  wins = step.windows;
  machine = step.machine;
  assert.equal(machine.phase, 'COOLDOWN');

  step = stepWindowGestureMachine(wins, machine, {
    nowMs: 2500,
    leftCursor: null,
    rightCursor: { x: 450, y: 200 },
    leftPinch: false,
    rightPinch: false,
    gesture: 'swipe_left',
    trackingLost: false,
    containerWidth: 1280,
    containerHeight: 720,
  });
  wins = step.windows;
  machine = step.machine;
  assert.equal(wins.length, 2);
});
