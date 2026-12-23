import React, { useCallback, useEffect, useState } from 'react';
import {
  Camera,
  Delete,
  Languages,
  Space,
  Trash2,
  Volume2,
  VolumeX,
} from 'lucide-react';
import { apiClient } from '../../api/client';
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

  const loadISL = useCallback(async () => {
    try {
      const data = await apiClient.getISLState();
      setIsl(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load ISL workspace');
    }
  }, []);

  useEffect(() => {
    void loadISL();
    const timer = window.setInterval(() => {
      void loadISL();
    }, 1000);
    return () => window.clearInterval(timer);
  }, [loadISL]);

  const handleAction = async (
    action: 'space' | 'backspace' | 'clear' | 'confirm_speak' | 'stop_speech' | 'toggle_auto_speak'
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
      await onRefreshSystem();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to start ISL camera');
    }
  };

  const filteredVocab = (isl?.vocabulary ?? []).filter(
    (v) =>
      !vocabFilter.trim() ||
      v.label.toLowerCase().includes(vocabFilter.toLowerCase()) ||
      v.category.toLowerCase().includes(vocabFilter.toLowerCase())
  );

  const isISLCameraActive = status.camera_status === 'RUNNING' && status.active_mode === 'isl';

  return (
    <div className="space-y-5">
      {error && <ErrorBanner message={error} onRetry={loadISL} />}

      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        {/* Left 6 columns: Live ISL Preview + Current Sign */}
        <div className="space-y-5 lg:col-span-6">
          <Card className="overflow-hidden p-0">
            <div className="flex items-center justify-between border-b border-[var(--border-subtle)] px-4 py-2.5">
              <div className="flex items-center gap-2">
                <Languages className="h-4 w-4 text-indigo-400" />
                <span className="text-xs font-semibold text-slate-200">ISL Live Camera Feed</span>
              </div>
              <Badge tone={isISLCameraActive ? 'success' : 'neutral'}>
                {isISLCameraActive ? 'ISL ACTIVE' : status.camera_status}
              </Badge>
            </div>

            <div className="flex aspect-video items-center justify-center bg-slate-950">
              {status.camera_status === 'RUNNING' ? (
                <img
                  src="/api/live/stream"
                  alt="ISL Webcam Preview"
                  className="h-full w-full object-contain"
                />
              ) : (
                <div className="text-center px-6 space-y-3">
                  <p className="text-xs text-slate-400">
                    Start Live Recognition in ISL mode to translate supported alphabet, number,
                    static, and dynamic two-hand signs.
                  </p>
                  <Button variant="primary" onClick={() => void handleStartISLCamera()}>
                    <Camera className="h-3.5 w-3.5" />
                    Start ISL Camera
                  </Button>
                </div>
              )}
            </div>
          </Card>

          <Card>
            <div className="flex items-center justify-between">
              <h3 className="text-sm font-semibold text-slate-100">Detected Sign</h3>
              <Badge tone={isl && !isl.is_unknown ? 'success' : 'neutral'}>
                {isl?.category ?? 'unrecognized / idle'}
              </Badge>
            </div>
            <div className="mt-3 flex items-baseline justify-between">
              <span className="text-2xl font-bold text-slate-50">
                {isl?.current_sign ?? 'none'}
              </span>
              <span className="font-mono-num text-sm text-sky-300">
                {isl && !isl.is_unknown ? `${Math.round(isl.confidence * 100)}%` : '—'}
              </span>
            </div>
            <p className="mt-2 text-[11px] text-slate-400">
              Supports registered ISL alphabet, numbers, and curated static/dynamic/two-hand signs
              below — not unconstrained conversational ISL.
            </p>
          </Card>
        </div>

        {/* Right 6 columns: Text Buffer, Sentence Builder, TTS & Supported Vocabulary */}
        <div className="space-y-5 lg:col-span-6">
          <Card>
            <div className="flex items-center justify-between">
              <h2 className="text-sm font-semibold text-slate-100">Translation &amp; Sentence Buffer</h2>
              <Button
                variant={isl?.auto_speak ? 'primary' : 'secondary'}
                onClick={() => void handleAction('toggle_auto_speak')}
                className="px-2.5 py-1 text-xs"
              >
                {isl?.auto_speak ? <Volume2 className="h-3.5 w-3.5" /> : <VolumeX className="h-3.5 w-3.5" />}
                Auto-Speak: {isl?.auto_speak ? 'ON' : 'OFF'}
              </Button>
            </div>

            <div className="mt-3 space-y-2.5">
              <div className="rounded-lg border border-[var(--border-subtle)] bg-slate-950/60 p-3">
                <span className="text-[10px] uppercase tracking-wider text-slate-500">
                  Recognized Text Buffer
                </span>
                <p className="mt-1 min-h-6 font-mono text-sm text-slate-100">
                  {isl?.recognized_text || <span className="text-slate-600">Empty</span>}
                </p>
              </div>

              <div className="rounded-lg border border-[var(--border-subtle)] bg-slate-950/60 p-3">
                <span className="text-[10px] uppercase tracking-wider text-slate-500">
                  Sentence Preview
                </span>
                <p className="mt-1 min-h-6 text-sm text-sky-200">
                  {isl?.sentence_preview || <span className="text-slate-600">No active sentence</span>}
                </p>
              </div>
            </div>

            <div className="mt-3 flex flex-wrap gap-2">
              <Button variant="secondary" onClick={() => void handleAction('space')}>
                <Space className="h-3.5 w-3.5" /> Space
              </Button>
              <Button variant="secondary" onClick={() => void handleAction('backspace')}>
                <Delete className="h-3.5 w-3.5" /> Backspace
              </Button>
              <Button variant="primary" onClick={() => void handleAction('confirm_speak')}>
                <Volume2 className="h-3.5 w-3.5" /> Confirm &amp; Speak
              </Button>
              <Button variant="secondary" onClick={() => void handleAction('stop_speech')}>
                <VolumeX className="h-3.5 w-3.5" /> Stop Speech
              </Button>
              <Button variant="danger" onClick={() => void handleAction('clear')}>
                <Trash2 className="h-3.5 w-3.5" /> Clear
              </Button>
            </div>

            {isl && isl.confirmed_sentences.length > 0 && (
              <div className="mt-4 border-t border-[var(--border-subtle)] pt-3">
                <span className="text-xs font-semibold text-slate-300">Translation History</span>
                <ul className="mt-1.5 max-h-28 space-y-1 overflow-y-auto text-xs text-slate-400">
                  {isl.confirmed_sentences.map((s, idx) => (
                    <li key={idx} className="rounded bg-slate-950/50 px-2.5 py-1 text-slate-200">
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
                <h2 className="text-sm font-semibold text-slate-100">
                  Supported ISL Vocabulary ({isl?.vocabulary.length ?? 0})
                </h2>
                <p className="text-xs text-slate-400">Verified signs registered in ISLSignRegistry</p>
              </div>
              <input
                type="text"
                placeholder="Filter signs..."
                value={vocabFilter}
                onChange={(e) => setVocabFilter(e.target.value)}
                className="w-36 rounded-lg border border-[var(--border-subtle)] bg-slate-950 px-2.5 py-1 text-xs text-slate-200"
              />
            </div>

            <div className="mt-3 flex max-h-48 flex-wrap gap-1.5 overflow-y-auto">
              {filteredVocab.map((v) => (
                <span
                  key={`${v.category}-${v.label}`}
                  className="inline-flex items-center gap-1 rounded-md border border-[var(--border-subtle)] bg-slate-950/60 px-2 py-1 text-[11px] text-slate-200"
                >
                  <span className="font-semibold">{v.label}</span>
                  <span className="text-slate-500">({v.hand_mode === 'dual_hand' ? '2H' : '1H'})</span>
                </span>
              ))}
            </div>
          </Card>
        </div>
      </div>
    </div>
  );
};
