import { useEffect, useRef, useState } from 'react';
import { getLaunchToken } from '../../api/client';
import { mapLandmarkToContainer, smoothCursorPoint } from './coordinateMapper';
import type {
  CoordinateMetrics,
  CursorPoint,
  HandsFramePayload,
  TrackedHandPayload,
  WsConnectionStatus,
} from './types';

export interface UseHandTrackingOptions {
  enabled: boolean;
  containerRef: React.RefObject<HTMLElement | null>;
  objectFit?: 'cover' | 'contain';
  smoothingAlpha?: number;
}

export interface HandTrackingHookState {
  connectionStatus: WsConnectionStatus;
  frame: HandsFramePayload | null;
  primaryHand: TrackedHandPayload | null;
  leftCursor: CursorPoint | null;
  rightCursor: CursorPoint | null;
  primaryCursor: CursorPoint | null;
  trackingLost: boolean;
}

export function useHandTracking({
  enabled,
  containerRef,
  objectFit = 'cover',
  smoothingAlpha = 0.38,
}: UseHandTrackingOptions): HandTrackingHookState {
  const [connectionStatus, setConnectionStatus] = useState<WsConnectionStatus>('disconnected');
  const [frame, setFrame] = useState<HandsFramePayload | null>(null);
  const [leftCursor, setLeftCursor] = useState<CursorPoint | null>(null);
  const [rightCursor, setRightCursor] = useState<CursorPoint | null>(null);

  const leftSmoothRef = useRef<CursorPoint | null>(null);
  const rightSmoothRef = useRef<CursorPoint | null>(null);
  const reconnectAttemptRef = useRef(0);

  useEffect(() => {
    if (!enabled) {
      setConnectionStatus('disconnected');
      return;
    }

    let disposed = false;
    let ws: WebSocket | null = null;
    let reconnectTimer: number | null = null;

    const connect = () => {
      if (disposed) return;
      setConnectionStatus('connecting');

      const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
      const token = getLaunchToken();
      const qs = token ? `?token=${encodeURIComponent(token)}` : '';
      const url = `${proto}//${window.location.host}/ws/hands${qs}`;

      ws = new WebSocket(url);
      ws.onopen = () => {
        if (disposed) return;
        reconnectAttemptRef.current = 0;
        setConnectionStatus('connected');
      };

      ws.onmessage = (evt) => {
        if (disposed) return;
        try {
          const payload = JSON.parse(evt.data) as HandsFramePayload;
          setFrame(payload);

          const el = containerRef.current;
          const rect = el ? el.getBoundingClientRect() : { width: 1280, height: 720 };
          const metrics: CoordinateMetrics = {
            videoWidth: payload.frame_width || 1280,
            videoHeight: payload.frame_height || 720,
            containerWidth: rect.width || 1280,
            containerHeight: rect.height || 720,
            mirrored: payload.mirrored ?? true,
            objectFit,
            devicePixelRatio: window.devicePixelRatio || 1,
          };

          if (payload.left_hand?.landmarks?.[8]) {
            const mapped = mapLandmarkToContainer(payload.left_hand.landmarks[8], metrics);
            leftSmoothRef.current = smoothCursorPoint(leftSmoothRef.current, mapped, smoothingAlpha);
            setLeftCursor(leftSmoothRef.current);
          } else {
            leftSmoothRef.current = null;
            setLeftCursor(null);
          }

          if (payload.right_hand?.landmarks?.[8]) {
            const mapped = mapLandmarkToContainer(payload.right_hand.landmarks[8], metrics);
            rightSmoothRef.current = smoothCursorPoint(rightSmoothRef.current, mapped, smoothingAlpha);
            setRightCursor(rightSmoothRef.current);
          } else {
            rightSmoothRef.current = null;
            setRightCursor(null);
          }
        } catch {
          // Ignore malformed JSON frames
        }
      };

      ws.onclose = (evt) => {
        if (disposed) return;
        if (evt.code === 1008) {
          setConnectionStatus('unauthorized');
          return;
        }
        setConnectionStatus('disconnected');
        const delay = Math.min(4000, 350 * Math.pow(1.6, reconnectAttemptRef.current));
        reconnectAttemptRef.current += 1;
        reconnectTimer = window.setTimeout(connect, delay);
      };

      ws.onerror = () => {
        ws?.close();
      };
    };

    connect();

    return () => {
      disposed = true;
      if (reconnectTimer !== null) {
        window.clearTimeout(reconnectTimer);
      }
      ws?.close();
    };
  }, [enabled, containerRef, objectFit, smoothingAlpha]);

  const primaryHand = frame?.right_hand ?? frame?.left_hand ?? null;
  const primaryCursor = rightCursor ?? leftCursor;
  const trackingLost = !frame || frame.tracking_status !== 'TRACKING' || !primaryHand;

  return {
    connectionStatus,
    frame,
    primaryHand,
    leftCursor,
    rightCursor,
    primaryCursor,
    trackingLost,
  };
}
