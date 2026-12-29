export type NavRoute =
  | 'overview'
  | 'holo-desk'
  | 'live'
  | 'studio'
  | 'models'
  | 'isl'
  | 'gesture-os'
  | 'intelligence'
  | 'analytics'
  | 'profiles'
  | 'settings';

export type RecognitionMode = 'recognition' | 'studio' | 'isl' | 'gesture_os' | 'holo_desk';

export interface HandSummary {
  detected: boolean;
  hand?: string;
  gesture: string;
  gesture_type?: string;
  static_gesture?: string;
  dynamic_gesture?: string;
  confidence: number;
  finger_count: number;
  palm_facing?: string;
}

export interface CombinedGestureSummary {
  name: string;
  detected: boolean;
  confidence: number;
}

export interface PerformanceSample {
  timestamp: string;
  fps: number;
  latency_ms: number;
  hands_detected: number;
}

export interface SystemStatus {
  app_name: string;
  version: string;
  camera_status: string;
  camera_error?: string | null;
  camera_index?: number;
  live_paused?: boolean;
  active_mode: RecognitionMode | string;
  hands_detected: number;
  current_gesture: string;
  left_hand: HandSummary;
  right_hand: HandSummary;
  combined_gesture?: CombinedGestureSummary;
  fps: number;
  latency_ms: number;
  performance_history: PerformanceSample[];
  gesture_os: {
    state: string;
    registered_actions: number;
    active_mappings: number;
  };
  isl: {
    enabled: boolean;
    registered_signs: number;
    current_sign: string;
  };
  studio: {
    custom_gestures_count: number;
    models_count: number;
    active_models_count: number;
    active_model_name: string | null;
  };
}

export interface NotificationItem {
  id: string;
  level: 'info' | 'success' | 'warning' | 'error';
  title: string;
  message: string;
  timestamp: string;
}

export type GestureCategoryId =
  | 'static_single_hand'
  | 'dynamic_single_hand'
  | 'static_dual_hand'
  | 'dynamic_dual_hand';

export interface CustomGestureItem {
  gesture_id: string;
  name: string;
  description: string;
  category: GestureCategoryId;
  gesture_type: 'static' | 'dynamic';
  hand_mode: 'single_hand' | 'dual_hand';
  handedness: 'left' | 'right' | 'either' | 'both';
  created_at: string;
  updated_at: string;
  training_status: string;
  version: number;
  sample_count: number;
}

export interface DatasetSampleItem {
  sample_id: string;
  gesture_id: string;
  gesture_label: string;
  handedness: string;
  gesture_type: string;
  hand_mode: string;
  session_id: string;
  frame_count: number;
  duration_sec: number;
  created_at: string;
}

export interface DatasetStats {
  total_samples: number;
  counts_by_label: Record<string, number>;
  counts_by_handedness: Record<string, number>;
  counts_by_type: Record<string, number>;
  session_count: number;
  imbalance_warnings: string[];
}

export interface RecordingStatus {
  status: string;
  gesture_id?: string;
  gesture_name?: string;
  duration_sec?: number;
  elapsed_sec?: number;
  sample_id?: string;
  frame_count?: number;
  reason?: string;
}

export interface SplitMetrics {
  split_name: string;
  sample_count: number;
  accuracy: number;
  precision_macro: number;
  recall_macro: number;
  f1_macro: number;
  confusion_matrix: number[][];
  avg_inference_ms: number;
}

export interface ModelEvaluationMetrics {
  train_accuracy?: number;
  eval_accuracy?: number | null;
  eval_f1_macro?: number | null;
  train_metrics?: SplitMetrics;
  val_metrics?: SplitMetrics | null;
  test_metrics?: SplitMetrics | null;
  overfitting_detected?: boolean;
  warnings?: string[];
}

export interface ModelRecordItem {
  model_id: string;
  model_name: string;
  version: number;
  gesture_type: string;
  hand_mode: string;
  classes: string[];
  dataset_ref: string;
  algorithm: string;
  trained_at: string;
  evaluation_metrics: ModelEvaluationMetrics;
  model_path: string;
  sha256: string;
  compatibility: string;
  is_active: boolean;
}

export interface TrainingStatus {
  status: string;
  progress: number;
  message: string;
  logs: string[];
  model_id: string | null;
}

export interface ISLVocabItem {
  label: string;
  category: string;
  motion_type: string;
  hand_mode: string;
}

export interface ISLState {
  enabled: boolean;
  auto_speak: boolean;
  current_sign: string;
  confidence: number;
  category: string | null;
  is_unknown: boolean;
  detected_hand?: string;
  recognized_text: string;
  sentence_preview: string;
  confirmed_sentences: string[];
  prediction_history?: {
    label: string;
    confidence: number;
    hands_detected: number;
    detected_hand: string;
    timestamp: string;
  }[];
  supported_geometric_letters?: string[];
  trained_models_loaded?: boolean;
  sanket?: {
    status: string;
    loaded: boolean;
    model_name: string;
    version: string;
    checkpoint_present: boolean;
    device: string | null;
    num_classes: number;
    last_error: string | null;
    last_prediction?: {
      sign_label: string;
      class_index: number;
      confidence: number;
      hand_status: string;
      inference_latency_ms: number;
      recognition_status: string;
    } | null;
  };
  isl_vision?: {
    status: string;
    loaded: boolean;
    model_name: string;
    version: string;
    checkpoint_path: string;
    scaler_path: string;
    last_error: string | null;
    last_prediction?: {
      letter: string;
      confidence: number;
      inference_latency_ms: number;
      status: string;
      hand_count: number;
    } | null;
  };
  vocabulary: ISLVocabItem[];
}

export interface GestureOSMapping {
  mapping_id: string;
  gesture: string;
  action: string;
  hand: string;
  trigger_on?: string;
  cooldown_sec: number;
  enabled: boolean;
}

export interface GestureOSState {
  state: 'disabled' | 'active' | 'emergency_stopped' | string;
  status_label?: 'DISABLED' | 'READY' | 'ACTIVE' | 'ERROR' | 'EMERGENCY_STOP' | string;
  last_error?: string | null;
  cursor_control_enabled: boolean;
  registered_actions: string[];
  capabilities?: Record<string, boolean>;
  mappings: GestureOSMapping[];
  last_report?: {
    cursor_pos: number[] | null;
    drag_state: string;
    actions_executed: { action: string; success: boolean; message: string }[];
    latency_ms: number;
  } | null;
  mouse_sensitivity: number;
  scroll_speed: number;
  pinch_threshold: number;
}

export interface AnalyticsData {
  total_recognitions: number;
  gesture_counts: Record<string, number>;
  error_count: number;
  performance_history: PerformanceSample[];
  dataset: {
    total_samples: number;
    counts_by_label: Record<string, number>;
    counts_by_handedness: Record<string, number>;
    counts_by_type: Record<string, number>;
    session_count: number;
  };
  models: {
    model_id: string;
    model_name: string;
    version: number;
    algorithm: string;
    eval_accuracy?: number | null;
    train_accuracy?: number | null;
    is_active: boolean;
  }[];
}

export interface UserProfileItem {
  profile_id: string;
  name: string;
  preferred_hand: string;
  cursor_sensitivity: number;
  recognition_threshold: number;
  theme: string;
  camera_index: number;
}

export interface AppSettings {
  general: { app_name: string; version: string };
  camera: { device_index: number; width: number; height: number; fps: number };
  recognition: { static_confidence_threshold: number; smoothing_window: number };
  isl: { min_confidence: number; auto_speak_on_confirm: boolean };
  gesture_os: { default_cooldown_sec: number; cursor_control_enabled: boolean };
  storage: {
    datasets_dir: string;
    models_dir: string;
    db_path: string;
    local_processing_only: boolean;
  };
}

export interface IntelligenceState {
  active_profile_id: string;
  adaptive_learning: {
    opt_in_enabled: boolean;
    preferred_gestures: string[];
    threshold_offsets: Record<string, number>;
    correction_count: number;
    history: { timestamp: string; predicted: string; corrected: string }[];
  };
  two_hand_insight: {
    both_present: boolean;
    inter_hand_distance?: number | null;
    relative_layout: string;
    motion_relation: string;
    contextual_shortcut: string | null;
  };
  recent_conflicts: {
    target: string;
    candidates: string[];
    winner: string;
    reason: string;
  }[];
  automation: {
    rules: {
      rule_id: string;
      name: string;
      sequence: string[];
      action_type: string;
      action_param: string;
      enabled: boolean;
    }[];
    history: {
      event_id: string;
      rule_name: string;
      action_type: string;
      status: string;
      detail: string;
    }[];
  };
  last_benchmark: {
    iterations: number;
    total_ms: number;
    avg_latency_ms: number;
    estimated_throughput_fps: number;
    normalization_avg_us: number;
  } | null;
}
