export interface NormalizedLandmark {
  x: number;
  y: number;
  z: number;
}

export interface TrackedHandPayload {
  detected: boolean;
  handedness: 'Left' | 'Right';
  confidence: number;
  gesture: string;
  pinch: boolean;
  pinch_distance: number;
  index_tip: NormalizedLandmark;
  landmarks: NormalizedLandmark[];
}

export type HandTrackingStatus = 'TRACKING' | 'NO_HANDS' | 'PAUSED' | 'STOPPED' | 'ERROR';

export interface HandsFramePayload {
  sequence: number;
  timestamp: number;
  tracking_status: HandTrackingStatus;
  frame_width: number;
  frame_height: number;
  mirrored: boolean;
  left_hand: TrackedHandPayload | null;
  right_hand: TrackedHandPayload | null;
  hands: TrackedHandPayload[];
  gesture: string;
  emergency_stopped: boolean;
}

export interface CursorPoint {
  x: number;
  y: number;
}

export interface CoordinateMetrics {
  videoWidth: number;
  videoHeight: number;
  containerWidth: number;
  containerHeight: number;
  mirrored: boolean;
  objectFit: 'cover' | 'contain';
  devicePixelRatio?: number;
}

export type WsConnectionStatus = 'connecting' | 'connected' | 'disconnected' | 'unauthorized';
