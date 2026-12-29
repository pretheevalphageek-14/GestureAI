import type {
  AnalyticsData,
  AppSettings,
  CustomGestureItem,
  DatasetSampleItem,
  DatasetStats,
  GestureCategoryId,
  GestureOSState,
  ISLState,
  IntelligenceState,
  ModelRecordItem,
  NotificationItem,
  RecognitionMode,
  RecordingStatus,
  SystemStatus,
  TrainingStatus,
  UserProfileItem,
} from '../types/system';

const TOKEN_STORAGE_KEY = 'gestureai_launch_token';

export function getLaunchToken(): string | null {
  if (typeof document !== 'undefined') {
    const meta = document.querySelector('meta[name="gestureai-launch-token"]');
    const metaVal = meta?.getAttribute('content')?.trim();
    if (metaVal) return metaVal;
  }
  if (typeof window !== 'undefined') {
    const params = new URLSearchParams(window.location.search);
    const qToken = params.get('token')?.trim();
    if (qToken) {
      sessionStorage.setItem(TOKEN_STORAGE_KEY, qToken);
      params.delete('token');
      const cleanUrl = `${window.location.pathname}${params.toString() ? `?${params.toString()}` : ''}${window.location.hash}`;
      window.history.replaceState({}, '', cleanUrl);
      return qToken;
    }
    const stored = sessionStorage.getItem(TOKEN_STORAGE_KEY);
    if (stored) return stored;
  }
  return null;
}

export function setLaunchToken(token: string): void {
  if (typeof window !== 'undefined' && token.trim()) {
    sessionStorage.setItem(TOKEN_STORAGE_KEY, token.trim());
  }
}

export function buildStreamUrl(streamKey: number): string {
  const token = getLaunchToken();
  const base = `/api/live/stream?k=${streamKey}`;
  return token ? `${base}&token=${encodeURIComponent(token)}` : base;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const token = getLaunchToken();
  const headers: Record<string, string> = {
    'Content-Type': 'application/json',
    ...(init?.headers as Record<string, string> | undefined),
  };
  if (token) {
    headers['X-GestureAI-Token'] = token;
  }
  const res = await fetch(path, {
    ...init,
    headers,
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(text || `HTTP ${res.status}`);
  }
  return (await res.json()) as T;
}

export const apiClient = {
  getHealth: () => request<{ status: string; version: string }>('/api/health'),
  getStatus: () => request<SystemStatus>('/api/status'),
  setMode: (mode: RecognitionMode) =>
    request<{ active_mode: string }>('/api/mode', {
      method: 'POST',
      body: JSON.stringify({ mode }),
    }),
  getNotifications: () => request<{ items: NotificationItem[] }>('/api/notifications'),
  clearNotifications: () => request<{ status: string }>('/api/notifications', { method: 'DELETE' }),
  triggerEmergencyStop: () =>
    request<{ state: string; reason: string }>('/api/emergency-stop', { method: 'POST' }),
  listCameras: () => request<{ cameras: number[] }>('/api/live/cameras'),
  startLive: (camera_index: number, mode?: RecognitionMode) =>
    request<{ camera_status: string; camera_index: number; active_mode: string }>('/api/live/start', {
      method: 'POST',
      body: JSON.stringify({ camera_index, mode }),
    }),
  stopLive: () => request<{ camera_status: string }>('/api/live/stop', { method: 'POST' }),
  pauseLive: (paused: boolean) =>
    request<{ paused: boolean; camera_status: string }>('/api/live/pause', {
      method: 'POST',
      body: JSON.stringify({ paused }),
    }),
  listStudioGestures: (category?: string, search?: string) => {
    const params = new URLSearchParams();
    if (category) params.set('category', category);
    if (search) params.set('search', search);
    const qs = params.toString();
    return request<{ items: CustomGestureItem[] }>(`/api/studio/gestures${qs ? `?${qs}` : ''}`);
  },
  createStudioGesture: (payload: {
    name: string;
    category: GestureCategoryId;
    description: string;
    handedness?: string;
  }) =>
    request<CustomGestureItem>('/api/studio/gestures', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  updateStudioGesture: (
    gestureId: string,
    payload: { name?: string; description?: string; handedness?: string }
  ) =>
    request<CustomGestureItem>(`/api/studio/gestures/${gestureId}`, {
      method: 'PATCH',
      body: JSON.stringify(payload),
    }),
  deleteStudioGesture: (gestureId: string) =>
    request<{ status: string; gesture_id: string }>(`/api/studio/gestures/${gestureId}`, {
      method: 'DELETE',
    }),
  listStudioSamples: (gestureId?: string) => {
    const qs = gestureId ? `?gesture_id=${encodeURIComponent(gestureId)}` : '';
    return request<{ items: DatasetSampleItem[]; stats: DatasetStats }>(`/api/studio/samples${qs}`);
  },
  deleteStudioSample: (sampleId: string) =>
    request<{ status: string; sample_id: string }>(`/api/studio/samples/${sampleId}`, {
      method: 'DELETE',
    }),
  getRecordingStatus: () => request<RecordingStatus>('/api/studio/record/status'),
  startRecording: (gestureId: string, durationSec: number) =>
    request<RecordingStatus>('/api/studio/record/start', {
      method: 'POST',
      body: JSON.stringify({ gesture_id: gestureId, duration_sec: durationSec }),
    }),
  cancelRecording: () =>
    request<RecordingStatus>('/api/studio/record/cancel', { method: 'POST' }),
  listModels: () => request<{ items: ModelRecordItem[] }>('/api/models'),
  getTrainingStatus: () => request<TrainingStatus>('/api/models/training-status'),
  trainModel: (payload: {
    model_name: string;
    algorithm: string;
    gesture_type: string;
    hand_mode: string;
    random_seed: number;
    activate: boolean;
  }) =>
    request<{ model: ModelRecordItem; evaluation: unknown }>('/api/models/train', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  activateModel: (modelId: string) =>
    request<ModelRecordItem>(`/api/models/${modelId}/activate`, { method: 'POST' }),
  deactivateModel: (modelId: string) =>
    request<ModelRecordItem>(`/api/models/${modelId}/deactivate`, { method: 'POST' }),
  deleteModel: (modelId: string) =>
    request<{ status: string; model_id: string }>(`/api/models/${modelId}`, {
      method: 'DELETE',
    }),
  getISLState: () => request<ISLState>('/api/isl/state'),
  loadSanketModel: () => request<{ status: string; loaded: boolean }>('/api/isl/sanket/load', { method: 'POST' }),
  unloadSanketModel: () => request<{ status: string; loaded: boolean }>('/api/isl/sanket/unload', { method: 'POST' }),
  loadISLVisionModel: () => request<{ status: string; loaded: boolean }>('/api/isl/vision/load', { method: 'POST' }),
  unloadISLVisionModel: () => request<{ status: string; loaded: boolean }>('/api/isl/vision/unload', { method: 'POST' }),
  islAction: (
    action:
      | 'space'
      | 'backspace'
      | 'delete_last'
      | 'confirm_letter'
      | 'toggle_enabled'
      | 'clear'
      | 'confirm_speak'
      | 'stop_speech'
      | 'toggle_auto_speak'
  ) =>
    request<ISLState>('/api/isl/action', {
      method: 'POST',
      body: JSON.stringify({ action }),
    }),
  getGestureOSState: () => request<GestureOSState>('/api/gesture-os/state'),
  enableGestureOS: () => request<GestureOSState>('/api/gesture-os/enable', { method: 'POST' }),
  disableGestureOS: () => request<GestureOSState>('/api/gesture-os/disable', { method: 'POST' }),
  resetGestureOSEStop: () =>
    request<GestureOSState>('/api/gesture-os/reset-estop', { method: 'POST' }),
  toggleGestureOSMapping: (mappingId: string) =>
    request<GestureOSState>(`/api/gesture-os/mappings/${mappingId}/toggle`, { method: 'POST' }),
  updateGestureOSConfig: (payload: {
    cursor_control_enabled?: boolean;
    mouse_sensitivity?: number;
    scroll_speed?: number;
    pinch_threshold?: number;
  }) =>
    request<GestureOSState>('/api/gesture-os/config', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  getAnalytics: () => request<AnalyticsData>('/api/analytics'),
  listProfiles: () => request<{ active_profile_id: string; items: UserProfileItem[] }>('/api/profiles'),
  createProfile: (payload: Omit<UserProfileItem, 'profile_id'>) =>
    request<UserProfileItem>('/api/profiles', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  activateProfile: (profileId: string) =>
    request<UserProfileItem>(`/api/profiles/${profileId}/activate`, { method: 'POST' }),
  deleteProfile: (profileId: string) =>
    request<{ status: string }>(`/api/profiles/${profileId}`, { method: 'DELETE' }),
  getSettings: () => request<AppSettings>('/api/settings'),
  updateSettings: (payload: Partial<AppSettings>) =>
    request<AppSettings>('/api/settings', {
      method: 'PUT',
      body: JSON.stringify(payload),
    }),
  resetSettings: () => request<AppSettings>('/api/settings/reset', { method: 'POST' }),
  getIntelligenceState: () => request<IntelligenceState>('/api/intelligence/state'),
  setAdaptiveOptIn: (enabled: boolean) =>
    request<IntelligenceState>('/api/intelligence/adaptive/opt-in', {
      method: 'POST',
      body: JSON.stringify({ enabled }),
    }),
  submitAdaptiveFeedback: (payload: {
    predicted_gesture: string;
    corrected_gesture: string;
    consent_confirmed: boolean;
  }) =>
    request<IntelligenceState>('/api/intelligence/adaptive/feedback', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  runBenchmark: (iterations = 80) =>
    request<NonNullable<IntelligenceState['last_benchmark']>>(
      `/api/intelligence/benchmark?iterations=${iterations}`,
      { method: 'POST' }
    ),
  addAutomationRule: (payload: {
    name: string;
    sequence: string[];
    action_type: string;
    action_param: string;
  }) =>
    request<{ rule_id: string }>('/api/intelligence/automation/rules', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  deleteAutomationRule: (ruleId: string) =>
    request<{ status: string }>(`/api/intelligence/automation/rules/${ruleId}`, {
      method: 'DELETE',
    }),
  getSystemCapabilities: () =>
    request<{
      os: string;
      python_version: string;
      cpu_count: number;
      opencv_version: string;
      windows_supported: boolean;
      execution_mode: string;
    }>('/api/system/capabilities'),
  getDbHealth: () =>
    request<{
      studio: { healthy: boolean; schema_version: number; integrity: string };
      isl: { healthy: boolean; schema_version: number; integrity: string };
    }>('/api/system/db-health'),
  createBackup: () =>
    request<{ backup_path: string; file_count: number; size_bytes: number }>('/api/system/backup', {
      method: 'POST',
    }),
  exportDiagnostics: () =>
    request<{ diagnostic_path: string; size_bytes: number }>('/api/system/diagnostics', {
      method: 'POST',
    }),
  checkUpdates: () =>
    request<{ current_version: string; latest_version: string; update_available: boolean; release_notes: string }>(
      '/api/system/update-check',
      { method: 'POST' }
    ),

  // Phases 1-5: Modes, Wheel, Quick Pause, Air Dial, Interactive Tools, ISL Practice/Captions, Auto-Lock
  getInteractionModes: () =>
    request<{ active_mode: string; cursor_suspended: boolean; os_state: string }>('/api/gesture-os/modes'),
  switchInteractionMode: (mode: string) =>
    request<{ active_mode: string; cursor_suspended: boolean; os_state: string }>(`/api/gesture-os/modes/${mode}`, {
      method: 'POST',
    }),
  quickPauseAction: (action: 'pause' | 'resume') =>
    request<{ ok: boolean; is_paused: boolean; os_state: string }>('/api/gesture-os/quick-pause', {
      method: 'POST',
      body: JSON.stringify({ action }),
    }),
  getGestureWheel: () =>
    request<{
      is_open: boolean;
      highlighted_item_id: string | null;
      config: {
        sensitivity: number;
        controlling_hand: string;
        main_ring: Array<{ id: string; label: string; icon: string; action: string; color: string; enabled: boolean }>;
      };
    }>('/api/gesture-os/wheel'),
  updateGestureWheel: (payload: Record<string, unknown>) =>
    request<{ config: Record<string, unknown> }>('/api/gesture-os/wheel', {
      method: 'PUT',
      body: JSON.stringify(payload),
    }),
  resetGestureWheel: () =>
    request<{ config: Record<string, unknown> }>('/api/gesture-os/wheel/reset', { method: 'POST' }),
  getAirDial: () =>
    request<{ active: boolean; target: string; value: number; sensitivity: number }>('/api/gesture-os/air-dial'),
  configureAirDial: (payload: { target?: 'volume' | 'brightness'; sensitivity?: number }) =>
    request<{ active: boolean; target: string; value: number; sensitivity: number }>('/api/gesture-os/air-dial', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  controlAirDrawing: (payload: { action: 'undo' | 'clear' | 'save' | 'brush'; brush_size?: number; color_hex?: string }) =>
    request<{ stroke_count: number; brush_size: number; color_hex: string; saved_path?: string }>('/api/gesture-os/air-drawing', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  getAutoLock: () =>
    request<{
      enabled: boolean;
      os_active: boolean;
      user_present: boolean;
      countdown_active: boolean;
      countdown_remaining_sec: number;
      inactivity_timeout_sec: number;
      detector_available: boolean;
    }>('/api/security/auto-lock'),
  configureAutoLock: (payload: { enabled?: boolean; inactivity_timeout_sec?: number; countdown_sec?: number }) =>
    request<{
      enabled: boolean;
      countdown_active: boolean;
      countdown_remaining_sec: number;
      inactivity_timeout_sec: number;
    }>('/api/security/auto-lock', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  cancelAutoLock: () =>
    request<{ countdown_active: boolean }>('/api/security/auto-lock/cancel', { method: 'POST' }),

  getISLPracticeState: () =>
    request<{
      active: boolean;
      model_loaded: boolean;
      supported_letters: string[];
      target_letter: string;
      phase: string;
      prep_remaining_sec: number;
      last_attempt: {
        target_letter: string;
        predicted_letter: string;
        model_confidence: number;
        matched: boolean;
        feedback: string;
      } | null;
      note: string;
    }>('/api/isl/practice/state'),
  startISLPractice: (target_letter: string) =>
    request('/api/isl/practice/start', { method: 'POST', body: JSON.stringify({ target_letter }) }),
  retryISLPractice: () => request('/api/isl/practice/retry', { method: 'POST' }),
  stopISLPractice: () => request('/api/isl/practice/stop', { method: 'POST' }),
  getISLCaptionsState: () =>
    request<{
      paused: boolean;
      text: string;
      suggestions: string[];
      scope_note: string;
    }>('/api/isl/captions/state'),
  islCaptionsAction: (action: string, value?: string) =>
    request<{ paused: boolean; text: string; suggestions: string[]; scope_note: string }>('/api/isl/captions/action', {
      method: 'POST',
      body: JSON.stringify({ action, value }),
    }),

  // Holo Desk Phase 3: Clap Wake-Up & Mic Controls
  getHoloDeskState: () =>
    request<{
      holo_state: 'asleep' | 'booting' | 'awake';
      mic: { enabled: boolean; mic_status: string; last_error: string | null; wake_count: number };
      voice: {
        enabled: boolean;
        model_loaded: boolean;
        mic_status: string;
        last_error: string | null;
        last_transcript: string;
        last_response: string;
      };
      pending_actions: Array<{ action: string; target: string | null; timestamp: number }>;
    }>('/api/holodesk/state'),
  setHoloDeskMic: (enabled: boolean) =>
    request<{
      holo_state: 'asleep' | 'booting' | 'awake';
      mic: { enabled: boolean; mic_status: string; last_error: string | null; wake_count: number };
    }>('/api/holodesk/mic', {
      method: 'POST',
      body: JSON.stringify({ enabled }),
    }),
  wakeHoloDesk: () => request<{ holo_state: 'asleep' | 'booting' | 'awake' }>('/api/holodesk/wake', { method: 'POST' }),
  sleepHoloDesk: () => request<{ holo_state: 'asleep' | 'booting' | 'awake' }>('/api/holodesk/sleep', { method: 'POST' }),
  enableHoloVoice: () => request('/api/holodesk/voice/enable', { method: 'POST' }),
  disableHoloVoice: () => request('/api/holodesk/voice/disable', { method: 'POST' }),
  sendHoloVoiceCommand: (transcript: string) =>
    request<{ executed: boolean; reason: string; intent: string | null; target?: string; spoken_response?: string }>(
      '/api/holodesk/voice/command',
      {
        method: 'POST',
        body: JSON.stringify({ transcript }),
      }
    ),
  getHoloCameras: () =>
    request<{
      cameras: Array<{
        city: string;
        display_name: string;
        stream_url: string;
        provider: string;
        embed_url: string;
        enabled: boolean;
        metadata: { lat?: number; lng?: number; country?: string; note?: string };
      }>;
    }>('/api/holodesk/cameras'),
  updateHoloCameras: (cameras: Array<Record<string, unknown>>) =>
    request<{ cameras: Array<Record<string, unknown>> }>('/api/holodesk/cameras', {
      method: 'PUT',
      body: JSON.stringify({ cameras }),
    }),
  getHoloSystemMonitor: () =>
    request<{
      cpu_percent: number;
      ram_percent: number;
      ram_used_gb: number;
      ram_total_gb: number;
      process_memory_mb: number;
      gpu: {
        available: boolean;
        name: string | null;
        utilization_pct: number | null;
        memory_used_mb: number | null;
        memory_total_mb: number | null;
        temperature_c: number | null;
        reason: string | null;
      };
      high_alert_active: boolean;
      camera_status: string;
      tracking_status: string;
      voice_status: string;
      holo_state: string;
    }>('/api/holodesk/system-monitor'),
};
