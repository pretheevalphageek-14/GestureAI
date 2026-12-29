import type { CoordinateMetrics, CursorPoint, NormalizedLandmark } from './types';

function clamp(v: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, v));
}

/**
 * Map a normalized MediaPipe landmark [0, 1] into rendered container pixel coordinates,
 * accounting for video aspect ratio, object-fit (cover/contain), cropping, mirroring,
 * devicePixelRatio alignment, and container boundaries.
 */
export function mapLandmarkToContainer(
  landmark: NormalizedLandmark,
  metrics: CoordinateMetrics
): CursorPoint {
  const vw = Math.max(1, metrics.videoWidth);
  const vh = Math.max(1, metrics.videoHeight);
  const cw = Math.max(1, metrics.containerWidth);
  const ch = Math.max(1, metrics.containerHeight);

  const nx = clamp(landmark.x, 0, 1);
  const ny = clamp(landmark.y, 0, 1);
  // Backend camera frames are mirrored when mirrored=true; if mirrored=false and display flips, invert X.
  const effectiveX = metrics.mirrored ? nx : 1 - nx;

  const videoAspect = vw / vh;
  const containerAspect = cw / ch;

  let renderW = cw;
  let renderH = ch;
  let offsetX = 0;
  let offsetY = 0;

  if (metrics.objectFit === 'cover') {
    if (containerAspect > videoAspect) {
      renderW = cw;
      renderH = cw / videoAspect;
      offsetY = (ch - renderH) / 2;
    } else {
      renderH = ch;
      renderW = ch * videoAspect;
      offsetX = (cw - renderW) / 2;
    }
  } else {
    if (containerAspect > videoAspect) {
      renderH = ch;
      renderW = ch * videoAspect;
      offsetX = (cw - renderW) / 2;
    } else {
      renderW = cw;
      renderH = cw / videoAspect;
      offsetY = (ch - renderH) / 2;
    }
  }

  const dpr = Math.max(1, metrics.devicePixelRatio ?? 1);
  const rawX = clamp(offsetX + effectiveX * renderW, 0, cw);
  const rawY = clamp(offsetY + ny * renderH, 0, ch);
  return {
    x: Math.round(rawX * dpr) / dpr,
    y: Math.round(rawY * dpr) / dpr,
  };
}

/**
 * Exponential moving average (EMA) smoothing for jitter-free cursor tracking.
 */
export function smoothCursorPoint(
  prev: CursorPoint | null,
  target: CursorPoint,
  alpha = 0.38
): CursorPoint {
  if (!prev) {
    return target;
  }
  const a = clamp(alpha, 0.05, 1.0);
  return {
    x: prev.x + a * (target.x - prev.x),
    y: prev.y + a * (target.y - prev.y),
  };
}
