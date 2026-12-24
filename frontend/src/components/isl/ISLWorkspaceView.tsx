import React, { useCallback, useEffect, useState } from 'react';
import {
  Camera,
  Check,
  Delete,
  Languages,
  Space,
  Square,
  Trash2,
  Volume2,
  VolumeX,
} from 'lucide-react';
import { apiClient, buildStreamUrl } from '../../api/client';
import type { ISLState, SystemStatus } from '../../types/system';
import { Badge, Button, Card, ErrorBanner } from '../ui/Primitives';

interface ISLWorkspaceViewProps {
  status: SystemStatus;
  onRefreshSystem: () => Promise<void>;
}

export const ISLWorkspaceView: React.FC<ISLWorkspaceViewProps> = ({ status, onRefreshSystem }) => {
  const [isl, setIsl] = useState<ISLState | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [vocabFilter, setVocabFilter] = useState('');
  const [streamKey, setStreamKey] = useState(0);
  const [practice, setPractice] = useState<{
    active: boolean;
    model_loaded: boolean;
    supported_letters: string[];
    target_letter: string;
    phase: string;
    prep_remaining_sec: number;
    last_attempt: { target_letter: string; predicted_letter: string; model_confidence: number; matched: boolean; feedback: string } | null;
    note: string;
  } | null>(null);
  const [captions, setCaptions] = useState<{
    paused: boolean;
    text: string;
    suggestions: string[];
    scope_note: string;
  } | null>(null);

  const loadISL = useCallback(async () => {
    try {
      const [data, prac, cap] = await Promise.all([
        apiClient.getISLState(),
        apiClient.getISLPracticeState(),
        apiClient.getISLCaptionsState(),
      ]);
      setIsl(data);
      setPractice(prac);
      setCaptions(cap);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load ISL workspace');
    }
  }, []);

  useEffect(() => {
    void loadISL();
    const timer = window.setInterval(() => {
      void loadISL();
    }, 600);
    return () => window.clearInterval(timer);
  }, [loadISL]);

  const handleAction = async (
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
  ) => {
    setError(null);
    try {
      const updated = await apiClient.islAction(action);
      setIsl(updated);
      await onRefreshSystem();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'ISL action failed');
    }
  };

  const handleStartISLCamera = async () => {
    setError(null);
    try {
      await apiClient.startLive(status.camera_index ?? 0, 'isl');
      setStreamKey((k) => k + 1);
      await onRefreshSystem();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to start ISL camera');
    }
  };

  const handleStopISLCamera = async () => {
    setError(null);
    try {
      await apiClient.stopLive();
      await onRefreshSystem();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to stop ISL camera');
    }
  };

  const filteredVocab = (isl?.vocabulary ?? []).filter(
    (v) =>
      !vocabFilter.trim() ||
      v.label.toLowerCase().includes(vocabFilter.toLowerCase()) ||
      v.category.toLowerCase().includes(vocabFilter.toLowerCase())
  );

  const cameraRunning = status.camera_status === 'RUNNING';
  const isISLCameraActive = cameraRunning && status.active_mode === 'isl';

  return (
    <div className="space-y-5">
      {(error || status.camera_error) && (
        <ErrorBanner
          message={error ?? `Camera Error: ${status.camera_error}`}
          onRetry={handleStartISLCamera}
        />
      )}

      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        {/* Left 6 columns: Live ISL Preview + Current Sign */}
        <div className="space-y-5 lg:col-span-6">
          <Card className="overflow-hidden p-0">
            <div className="flex items-center justify-between border-b border-[var(--border-subtle)] px-4 py-2.5">
              <div className="flex items-center gap-2">
                <Languages className="h-4 w-4 text-[var(--accent-primary)]" />
                <span className="text-xs font-semibold uppercase tracking-wider text-[var(--text-primary)]">
                  ISL Live Camera Feed
                </span>
              </div>
              <div className="flex items-center gap-2">
                <Badge tone={isISLCameraActive ? 'success' : 'neutral'}>
                  {isISLCameraActive ? 'ISL ACTIVE' : status.camera_status}
                </Badge>
                {cameraRunning ? (
                  <Button
                    variant="danger"
                    onClick={() => void handleStopISLCamera()}
                    className="px-2 py-1 text-xs"
                  >
                    <Square className="h-3 w-3" /> Stop
                  </Button>
                ) : (
                  <Button
                    variant="primary"
                    onClick={() => void handleStartISLCamera()}
                    className="px-2 py-1 text-xs"
                  >
                    <Camera className="h-3 w-3" /> Start ISL
                  </Button>
                )}
              </div>
            </div>

            <div className="flex aspect-video items-center justify-center bg-black">
              {cameraRunning ? (
                <img
                  key={streamKey}
                  src={buildStreamUrl(streamKey)}
                  alt="ISL Webcam Preview"
                  className="h-full w-full object-contain"
                />
              ) : (
                <div className="px-6 text-center space-y-3">
                  <p className="text-xs text-[var(--text-secondary)]">
                    Start ISL recognition to stream live landmarks and classify supported ISL signs.
                  </p>
                  <Button variant="primary" onClick={() => void handleStartISLCamera()}>
                    <Camera className="h-3.5 w-3.5" />
                    Start ISL Recognition
                  </Button>
                </div>
              )}
            </div>
          </Card>

          <Card>
            <div className="flex items-center justify-between">
              <h3 className="text-xs font-semibold uppercase tracking-wider text-[var(--text-secondary)]">
                Current Predicted Sign
              </h3>
              <div className="flex items-center gap-2">
                <Badge tone="neutral">Hand: {isl?.detected_hand ?? 'none'}</Badge>
                <Badge tone={isl && !isl.is_unknown ? 'success' : 'neutral'}>
                  {isl?.category ?? 'unrecognized / idle'}
                </Badge>
              </div>
            </div>
            <div className="mt-3 flex items-baseline justify-between">
              <span className="text-3xl font-bold tracking-tight text-[var(--text-primary)]">
                {isl?.current_sign ?? 'none'}
              </span>
              <span className="font-mono-num text-base font-semibold text-[var(--accent-primary)]">
                {isl && !isl.is_unknown ? `${Math.round(isl.confidence * 100)}%` : '—'}
              </span>
            </div>
            <p className="mt-2 text-[11px] text-[var(--text-secondary)]">
              Built-in geometric letters:{' '}
              <span className="font-mono text-[var(--text-primary)]">
                {(isl?.supported_geometric_letters ?? ['C', 'I', 'L', 'O', 'U', 'V']).join(', ')}
              </span>{' '}
              + numbers &amp; curated words.{' '}
              {isl?.trained_models_loaded
                ? 'Pretrained ISL model active.'
                : 'No trained/pretrained ISL checkpoint loaded yet (2-hand/word signs require checkpoint).'}
            </p>

            {isl?.sanket && (
              <div className="mt-3 border-t border-[var(--border-subtle)] pt-3 text-xs">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <span className="font-semibold text-[var(--text-primary)]">
                      {isl.sanket.model_name} ({isl.sanket.version})
                    </span>{' '}
                    <Badge
                      tone={
                        isl.sanket.loaded
                          ? 'success'
                          : isl.sanket.status === 'CHECKPOINT_MISSING'
                            ? 'warning'
                            : 'neutral'
                      }
                    >
                      {isl.sanket.status}
                    </Badge>
                    {isl.sanket.last_prediction && (
                      <span className="ml-2 font-mono-num text-[var(--text-secondary)]">
                        {isl.sanket.last_prediction.inference_latency_ms} ms
                      </span>
                    )}
                  </div>
                  <div className="flex gap-1.5">
                    {!isl.sanket.loaded ? (
                      <Button
                        variant="secondary"
                        onClick={() =>
                          void apiClient
                            .loadSanketModel()
                            .then(loadISL)
                            .catch((e) => setError(e instanceof Error ? e.message : 'Load failed'))
                        }
                        className="px-2 py-1 text-[11px]"
                      >
                        Load Sanket (262)
                      </Button>
                    ) : (
                      <Button
                        variant="secondary"
                        onClick={() => void apiClient.unloadSanketModel().then(loadISL)}
                        className="px-2 py-1 text-[11px]"
                      >
                        Unload
                      </Button>
                    )}
                  </div>
                </div>
                {isl.sanket.last_error && (
                  <p className="mt-1 text-[11px] text-amber-300">{isl.sanket.last_error}</p>
                )}
              </div>
            )}
            {isl?.isl_vision && (
              <div className="mt-3 border-t border-[var(--border-subtle)] pt-3 text-xs">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <span className="font-semibold text-[var(--text-primary)]">
                      {isl.isl_vision.model_name} ({isl.isl_vision.version})
                    </span>{' '}
                    <Badge tone={isl.isl_vision.loaded ? 'success' : 'neutral'}>
                      {isl.isl_vision.status}
                    </Badge>
                    {isl.isl_vision.last_prediction && (
                      <span className="ml-2 font-mono-num text-[var(--text-secondary)]">
                        {isl.isl_vision.last_prediction.letter} ·{' '}
                        {(isl.isl_vision.last_prediction.confidence * 100).toFixed(1)}% ·{' '}
                        {isl.isl_vision.last_prediction.inference_latency_ms} ms
                      </span>
                    )}
                  </div>
                  {!isl.isl_vision.loaded ? (
                    <Button
                      variant="secondary"
                      onClick={() =>
                        void apiClient.loadISLVisionModel().then(loadISL).catch((e) =>
                          setError(e instanceof Error ? e.message : 'ISL-Vision load failed'),
                        )
                      }
                      className="px-2 py-1 text-[11px]"
                    >
                      Load A–Z model
                    </Button>
                  ) : (
                    <Button
                      variant="secondary"
                      onClick={() => void apiClient.unloadISLVisionModel().then(loadISL)}
                      className="px-2 py-1 text-[11px]"
                    >
                      Unload A–Z model
                    </Button>
                  )}
                </div>
                {isl.isl_vision.last_error && (
                  <p className="mt-1 text-[11px] text-amber-300">{isl.isl_vision.last_error}</p>
                )}
              </div>
            )}
          </Card>
        </div>

        {/* Right 6 columns: Text Buffer, Sentence Builder, History & Supported Vocabulary */}
        <div className="space-y-5 lg:col-span-6">
          <Card>
            <div className="flex items-center justify-between">
              <h2 className="text-xs font-semibold uppercase tracking-wider text-[var(--text-secondary)]">
                Translation &amp; Sentence Buffer
              </h2>
              <Button
                variant={isl?.auto_speak ? 'primary' : 'secondary'}
                onClick={() => void handleAction('toggle_auto_speak')}
                className="px-2.5 py-1 text-xs"
              >
                {isl?.auto_speak ? (
                  <Volume2 className="h-3.5 w-3.5" />
                ) : (
                  <VolumeX className="h-3.5 w-3.5" />
                )}
                Auto-Speak: {isl?.auto_speak ? 'ON' : 'OFF'}
              </Button>
            </div>

            <div className="mt-3 space-y-2.5">
              <div className="rounded border border-[var(--border-subtle)] bg-black/40 p-3">
                <span className="text-[10px] uppercase tracking-wider text-[var(--text-secondary)]">
                  Confirmed Text Buffer
                </span>
                <p className="mt-1 min-h-6 font-mono text-sm text-[var(--text-primary)]">
                  {isl?.recognized_text || (
                    <span className="text-slate-500">Waiting for stable sign...</span>
                  )}
                </p>
              </div>

              <div className="rounded border border-[var(--border-subtle)] bg-black/40 p-3">
                <span className="text-[10px] uppercase tracking-wider text-[var(--text-secondary)]">
                  Sentence Preview
                </span>
                <p className="mt-1 min-h-6 text-sm text-[var(--accent-primary)]">
                  {isl?.sentence_preview || (
                    <span className="text-slate-500">No active sentence</span>
                  )}
                </p>
              </div>
            </div>

            <div className="mt-3 flex flex-wrap gap-2">
              <Button
                variant="primary"
                disabled={!isl || isl.is_unknown}
                onClick={() => void handleAction('confirm_letter')}
              >
                <Check className="h-3.5 w-3.5" /> Confirm Letter
              </Button>
              <Button variant="secondary" onClick={() => void handleAction('space')}>
                <Space className="h-3.5 w-3.5" /> Space
              </Button>
              <Button variant="secondary" onClick={() => void handleAction('delete_last')}>
                <Delete className="h-3.5 w-3.5" /> Delete Last
              </Button>
              <Button variant="secondary" onClick={() => void handleAction('confirm_speak')}>
                <Volume2 className="h-3.5 w-3.5" /> Confirm &amp; Speak
              </Button>
              <Button variant="secondary" onClick={() => void handleAction('stop_speech')}>
                <VolumeX className="h-3.5 w-3.5" /> Stop Speech
              </Button>
              <Button variant="danger" onClick={() => void handleAction('clear')}>
                <Trash2 className="h-3.5 w-3.5" /> Clear
              </Button>
            </div>

            {isl?.prediction_history && isl.prediction_history.length > 0 && (
              <div className="mt-4 border-t border-[var(--border-subtle)] pt-3">
                <span className="text-[11px] font-semibold uppercase tracking-wider text-[var(--text-secondary)]">
                  Recent Prediction History
                </span>
                <div className="mt-1.5 flex flex-wrap gap-1.5">
                  {isl.prediction_history.slice(0, 10).map((h, i) => (
                    <Badge key={i} tone="neutral">
                      {h.label} ({Math.round(h.confidence * 100)}%)
                    </Badge>
                  ))}
                </div>
              </div>
            )}

            {isl && isl.confirmed_sentences.length > 0 && (
              <div className="mt-4 border-t border-[var(--border-subtle)] pt-3">
                <span className="text-[11px] font-semibold uppercase tracking-wider text-[var(--text-secondary)]">
                  Spoken / Confirmed History
                </span>
                <ul className="mt-1.5 max-h-24 space-y-1 overflow-y-auto text-xs">
                  {isl.confirmed_sentences.map((s, idx) => (
                    <li
                      key={idx}
                      className="rounded border border-[var(--border-subtle)] bg-black/30 px-2.5 py-1 text-[var(--text-primary)]"
                    >
                      {s}
                    </li>
                  ))}
                </ul>
              </div>
            )}
          </Card>

          <Card>
            <div className="flex items-center justify-between gap-2">
              <div>
                <h2 className="text-xs font-semibold uppercase tracking-wider text-[var(--text-primary)]">
                  ISL Sign Registry ({isl?.vocabulary.length ?? 0})
                </h2>
                <p className="text-xs text-[var(--text-secondary)]">
                  Verified definitions in ISLSignRegistry
                </p>
              </div>
              <input
                type="text"
                placeholder="Filter signs..."
                value={vocabFilter}
                onChange={(e) => setVocabFilter(e.target.value)}
                className="w-36 border border-[var(--border-subtle)] bg-black/60 px-2.5 py-1 text-xs text-[var(--text-primary)]"
              />
            </div>

            <div className="mt-3 flex max-h-40 flex-wrap gap-1.5 overflow-y-auto">
              {filteredVocab.map((v) => (
                <span
                  key={`${v.category}-${v.label}`}
                  className="inline-flex items-center gap-1 border border-[var(--border-subtle)] bg-black/40 px-2 py-1 text-[11px] text-[var(--text-primary)]"
                >
                  <span className="font-semibold">{v.label}</span>
                  <span className="text-[var(--text-secondary)]">
                    ({v.hand_mode === 'dual_hand' ? '2H' : '1H'})
                  </span>
                </span>
              ))}
            </div>
          </Card>

          {/* Phase 4A: ISL Practice Mode */}
          {practice && (
            <Card className="space-y-3">
              <div className="flex items-center justify-between">
                <div>
                  <h2 className="text-xs font-semibold uppercase tracking-wider text-[var(--text-primary)]">
                    ISL Practice Mode
                  </h2>
                  <p className="text-[11px] text-[var(--text-secondary)]">{practice.note}</p>
                </div>
                <Badge tone={practice.model_loaded ? 'success' : 'neutral'}>
                  {practice.model_loaded ? 'A-Z MODEL READY' : 'MODEL NOT LOADED'}
                </Badge>
              </div>
              <div className="flex flex-wrap items-center gap-2 text-xs">
                <select
                  value={practice.target_letter}
                  onChange={(e) =>
                    void apiClient
                      .startISLPractice(e.target.value)
                      .then(() => loadISL())
                      .catch((err) => setError(err instanceof Error ? err.message : 'Practice error'))
                  }
                  className="border border-[var(--border-subtle)] bg-black/60 px-2 py-1 text-xs text-[var(--text-primary)]"
                >
                  {(practice.supported_letters.length ? practice.supported_letters : ['A']).map((l) => (
                    <option key={l} value={l}>{l}</option>
                  ))}
                </select>
                <Button variant="primary" onClick={() => void apiClient.startISLPractice(practice.target_letter).then(() => loadISL()).catch((err) => setError(err instanceof Error ? err.message : 'Load ISL Vision model first'))}>
                  Start Practice
                </Button>
                <Button variant="secondary" onClick={() => void apiClient.retryISLPractice().then(() => loadISL()).catch(() => undefined)}>
                  Retry
                </Button>
                <Button variant="secondary" onClick={() => void apiClient.stopISLPractice().then(() => loadISL())}>
                  Stop
                </Button>
              </div>
              {practice.active && (
                <div className="border border-[var(--border-subtle)] bg-black/40 p-2.5 text-xs">
                  <div>Target: <span className="font-bold">{practice.target_letter}</span> · Phase: <span className="font-mono">{practice.phase}</span> {practice.phase === 'preparing' ? `(${practice.prep_remaining_sec}s)` : ''}</div>
                  {practice.last_attempt && (
                    <div className="mt-1 text-[var(--text-secondary)]">
                      Predicted: <span className="text-[var(--text-primary)] font-semibold">{practice.last_attempt.predicted_letter}</span> · Model Confidence: {(practice.last_attempt.model_confidence * 100).toFixed(1)}% — {practice.last_attempt.feedback}
                    </div>
                  )}
                </div>
              )}
            </Card>
          )}

          {/* Phase 4B: Live Captions */}
          {captions && (
            <Card className="space-y-3">
              <div className="flex items-center justify-between">
                <div>
                  <h2 className="text-xs font-semibold uppercase tracking-wider text-[var(--text-primary)]">
                    Live ISL Captions
                  </h2>
                  <p className="text-[11px] text-[var(--text-secondary)]">{captions.scope_note}</p>
                </div>
                <Badge tone={captions.paused ? 'warning' : 'success'}>
                  {captions.paused ? 'PAUSED' : 'LIVE'}
                </Badge>
              </div>
              <textarea
                value={captions.text}
                onChange={(e) => void apiClient.islCaptionsAction('set_text', e.target.value).then(setCaptions)}
                rows={2}
                placeholder="Confirmed signs appear here..."
                className="w-full border border-[var(--border-subtle)] bg-black/60 p-2 text-xs text-[var(--text-primary)]"
              />
              {captions.suggestions.length > 0 && (
                <div className="flex flex-wrap gap-1.5">
                  {captions.suggestions.map((w) => (
                    <Button key={w} variant="secondary" onClick={() => void apiClient.islCaptionsAction('apply_suggestion', w).then(setCaptions)} className="px-2 py-0.5 text-[11px]">
                      {w}
                    </Button>
                  ))}
                </div>
              )}
              <div className="flex flex-wrap gap-2">
                <Button variant="secondary" onClick={() => void apiClient.islCaptionsAction(captions.paused ? 'resume' : 'pause').then(setCaptions)}>
                  {captions.paused ? 'Resume' : 'Pause'}
                </Button>
                <Button variant="primary" onClick={() => void apiClient.islCaptionsAction('speak').then(setCaptions)}>
                  Read Aloud
                </Button>
                <Button variant="danger" onClick={() => void apiClient.islCaptionsAction('clear').then(setCaptions)}>
                  Clear
                </Button>
              </div>
            </Card>
          )}
        </div>
      </div>
    </div>
  );
};
