import React, { useCallback, useEffect, useState } from 'react';
import {
  CheckCircle2,
  Cpu,
  Play,
  Power,
  PowerOff,
  Trash2,
} from 'lucide-react';
import { apiClient } from '../../api/client';
import type { ModelRecordItem, SplitMetrics, TrainingStatus } from '../../types/system';
import { Badge, Button, Card, EmptyState, ErrorBanner } from '../ui/Primitives';

interface ModelsTrainingViewProps {
  onRefreshSystem: () => Promise<void>;
}

function formatPct(val?: number | null): string {
  if (val === undefined || val === null) return '—';
  return `${(val * 100).toFixed(1)}%`;
}

export const ModelsTrainingView: React.FC<ModelsTrainingViewProps> = ({ onRefreshSystem }) => {
  const [models, setModels] = useState<ModelRecordItem[]>([]);
  const [trainingStatus, setTrainingStatus] = useState<TrainingStatus | null>(null);
  const [latestReports, setLatestReports] = useState<Record<string, SplitMetrics[]>>({});
  const [selectedModelId, setSelectedModelId] = useState<string | null>(null);
  const [compareModelId, setCompareModelId] = useState<string>('');
  const [error, setError] = useState<string | null>(null);

  // Training form
  const [modelName, setModelName] = useState('custom_gesture_v1');
  const [algorithm, setAlgorithm] = useState('random_forest');
  const [gestureType, setGestureType] = useState('static');
  const [handMode, setHandMode] = useState('single_hand');
  const [randomSeed, setRandomSeed] = useState(42);
  const [autoActivate, setAutoActivate] = useState(true);
  const [trainingBusy, setTrainingBusy] = useState(false);

  const loadModels = useCallback(async () => {
    try {
      const [mRes, tRes] = await Promise.all([
        apiClient.listModels(),
        apiClient.getTrainingStatus(),
      ]);
      setModels(mRes.items);
      setTrainingStatus(tRes);
      if (mRes.items.length > 0 && !selectedModelId) {
        setSelectedModelId(mRes.items[0].model_id);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load models');
    }
  }, [selectedModelId]);

  useEffect(() => {
    void loadModels();
  }, [loadModels]);

  const handleTrain = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!modelName.trim()) return;
    setTrainingBusy(true);
    setError(null);
    try {
      const res = await apiClient.trainModel({
        model_name: modelName.trim(),
        algorithm,
        gesture_type: gestureType,
        hand_mode: handMode,
        random_seed: randomSeed,
        activate: autoActivate,
      });
      const evalObj = res.evaluation as {
        train_metrics?: SplitMetrics;
        val_metrics?: SplitMetrics | null;
        test_metrics?: SplitMetrics | null;
      };
      const splits = [evalObj?.test_metrics, evalObj?.val_metrics, evalObj?.train_metrics].filter(
        (s): s is SplitMetrics => Boolean(s)
      );
      if (splits.length > 0) {
        setLatestReports((prev) => ({ ...prev, [res.model.model_id]: splits }));
      }
      setSelectedModelId(res.model.model_id);
      await loadModels();
      await onRefreshSystem();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Model training failed');
      const st = await apiClient.getTrainingStatus().catch(() => null);
      if (st) setTrainingStatus(st);
    } finally {
      setTrainingBusy(false);
    }
  };

  const handleToggleActive = async (m: ModelRecordItem) => {
    setError(null);
    try {
      if (m.is_active) {
        await apiClient.deactivateModel(m.model_id);
      } else {
        await apiClient.activateModel(m.model_id);
      }
      await loadModels();
      await onRefreshSystem();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Model activation failed');
    }
  };

  const handleDeleteModel = async (modelId: string) => {
    setError(null);
    try {
      await apiClient.deleteModel(modelId);
      if (selectedModelId === modelId) setSelectedModelId(null);
      await loadModels();
      await onRefreshSystem();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to delete model');
    }
  };

  const selectedModel = models.find((m) => m.model_id === selectedModelId) ?? null;
  const compareModel = models.find((m) => m.model_id === compareModelId) ?? null;
  const evalMetrics = selectedModel?.evaluation_metrics;
  const cachedSplits = selectedModel ? latestReports[selectedModel.model_id] : undefined;
  const primarySplit: SplitMetrics | null =
    cachedSplits?.[0] ??
    evalMetrics?.test_metrics ??
    evalMetrics?.val_metrics ??
    evalMetrics?.train_metrics ??
    null;

  return (
    <div className="space-y-5">
      {error && <ErrorBanner message={error} onRetry={loadModels} />}

      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        {/* Left 5 columns: Training Config + Progress Logs */}
        <div className="space-y-5 lg:col-span-5">
          <Card>
            <div className="flex items-center gap-2">
              <Cpu className="h-4 w-4 text-sky-400" />
              <h2 className="text-sm font-semibold text-slate-100">Train Custom Model</h2>
            </div>
            <p className="mt-0.5 text-xs text-slate-400">
              Trains and evaluates on recorded Studio samples using session-aware splitting
            </p>

            <form onSubmit={(e) => void handleTrain(e)} className="mt-4 space-y-3 text-xs">
              <div>
                <label className="mb-1 block text-slate-400">Model Name</label>
                <input
                  type="text"
                  required
                  value={modelName}
                  onChange={(e) => setModelName(e.target.value)}
                  className="w-full rounded-lg border border-[var(--border-subtle)] bg-slate-950 px-3 py-2 text-slate-100"
                />
              </div>

              <div className="grid grid-cols-2 gap-2.5">
                <div>
                  <label className="mb-1 block text-slate-400">Algorithm</label>
                  <select
                    value={algorithm}
                    onChange={(e) => setAlgorithm(e.target.value)}
                    className="w-full rounded-lg border border-[var(--border-subtle)] bg-slate-950 px-2.5 py-2 text-slate-100"
                  >
                    <option value="random_forest">Random Forest</option>
                    <option value="svm_rbf">SVM (RBF)</option>
                    <option value="knn_cosine">KNN (Cosine)</option>
                  </select>
                </div>
                <div>
                  <label className="mb-1 block text-slate-400">Random Seed</label>
                  <input
                    type="number"
                    value={randomSeed}
                    onChange={(e) => setRandomSeed(Number(e.target.value))}
                    className="w-full rounded-lg border border-[var(--border-subtle)] bg-slate-950 px-2.5 py-2 font-mono-num text-slate-100"
                  />
                </div>
              </div>

              <div className="grid grid-cols-2 gap-2.5">
                <div>
                  <label className="mb-1 block text-slate-400">Gesture Type</label>
                  <select
                    value={gestureType}
                    onChange={(e) => setGestureType(e.target.value)}
                    className="w-full rounded-lg border border-[var(--border-subtle)] bg-slate-950 px-2.5 py-2 text-slate-100"
                  >
                    <option value="static">Static</option>
                    <option value="dynamic">Dynamic</option>
                  </select>
                </div>
                <div>
                  <label className="mb-1 block text-slate-400">Hand Mode</label>
                  <select
                    value={handMode}
                    onChange={(e) => setHandMode(e.target.value)}
                    className="w-full rounded-lg border border-[var(--border-subtle)] bg-slate-950 px-2.5 py-2 text-slate-100"
                  >
                    <option value="single_hand">Single Hand</option>
                    <option value="dual_hand">Dual Hand</option>
                  </select>
                </div>
              </div>

              <label className="flex items-center gap-2 text-slate-300">
                <input
                  type="checkbox"
                  checked={autoActivate}
                  onChange={(e) => setAutoActivate(e.target.checked)}
                  className="rounded border-slate-700 bg-slate-950"
                />
                Activate model immediately after training
              </label>

              <Button variant="primary" disabled={trainingBusy} className="w-full justify-center">
                <Play className="h-3.5 w-3.5" />
                {trainingBusy ? 'Training...' : 'Start Training'}
              </Button>
            </form>
          </Card>

          <Card>
            <div className="flex items-center justify-between">
              <h2 className="text-sm font-semibold text-slate-100">Training Status &amp; Logs</h2>
              <Badge
                tone={
                  trainingStatus?.status === 'completed'
                    ? 'success'
                    : trainingStatus?.status === 'failed'
                      ? 'danger'
                      : 'neutral'
                }
              >
                {(trainingStatus?.status ?? 'idle').toUpperCase()}
              </Badge>
            </div>
            <p className="mt-1 text-xs text-slate-400">{trainingStatus?.message ?? 'Ready'}</p>
            <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
              <div
                className="h-full rounded-full bg-sky-400 transition-all"
                style={{ width: `${Math.round((trainingStatus?.progress ?? 0) * 100)}%` }}
              />
            </div>
            <div className="mt-3 max-h-40 space-y-1 overflow-y-auto rounded-lg border border-[var(--border-subtle)] bg-slate-950 p-2.5 font-mono text-[11px] text-slate-300">
              {trainingStatus?.logs?.length ? (
                trainingStatus.logs.map((line, i) => <div key={i}>{line}</div>)
              ) : (
                <span className="text-slate-500">No training logs yet.</span>
              )}
            </div>
          </Card>
        </div>

        {/* Right 7 columns: Model Registry + Evaluation + Confusion Matrix */}
        <div className="space-y-5 lg:col-span-7">
          <Card>
            <div className="flex items-center justify-between">
              <div>
                <h2 className="text-sm font-semibold text-slate-100">Model Registry</h2>
                <p className="text-xs text-slate-400">
                  {models.length} registered model version(s)
                </p>
              </div>
            </div>

            <div className="mt-3 space-y-2.5">
              {models.length === 0 ? (
                <EmptyState
                  title="No trained models yet"
                  description="Record at least 2 custom gesture classes in Studio, then train a model."
                />
              ) : (
                models.map((m) => (
                  <div
                    key={m.model_id}
                    onClick={() => setSelectedModelId(m.model_id)}
                    className={`cursor-pointer rounded-lg border p-3 transition-colors ${
                      selectedModelId === m.model_id
                        ? 'border-sky-500/60 bg-sky-500/10'
                        : 'border-[var(--border-subtle)] bg-slate-950/40 hover:border-slate-700'
                    }`}
                  >
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div className="flex items-center gap-2">
                        <span className="text-sm font-semibold text-slate-100">
                          {m.model_name}
                        </span>
                        <Badge tone="neutral">v{m.version}</Badge>
                        <Badge tone="info">{m.algorithm}</Badge>
                        {m.is_active && (
                          <Badge tone="success">
                            <CheckCircle2 className="mr-1 h-3 w-3" />
                            ACTIVE
                          </Badge>
                        )}
                      </div>
                      <div className="flex items-center gap-1.5">
                        <Button
                          variant={m.is_active ? 'secondary' : 'primary'}
                          onClick={() => void handleToggleActive(m)}
                          className="px-2.5 py-1 text-xs"
                        >
                          {m.is_active ? (
                            <>
                              <PowerOff className="h-3 w-3" /> Deactivate
                            </>
                          ) : (
                            <>
                              <Power className="h-3 w-3" /> Activate
                            </>
                          )}
                        </Button>
                        <Button
                          variant="danger"
                          onClick={() => void handleDeleteModel(m.model_id)}
                          className="px-2 py-1 text-xs"
                        >
                          <Trash2 className="h-3 w-3" />
                        </Button>
                      </div>
                    </div>
                    <p className="mt-1 text-xs text-slate-400">
                      {m.gesture_type} · {m.hand_mode} · Classes: {m.classes.join(', ')}
                    </p>
                  </div>
                ))
              )}
            </div>
          </Card>

          {selectedModel && (
            <Card>
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h2 className="text-sm font-semibold text-slate-100">
                    Evaluation Metrics · {selectedModel.model_name} v{selectedModel.version}
                  </h2>
                  <p className="text-xs text-slate-400">
                    Train / Validation / Test split performance &amp; confusion matrix
                  </p>
                </div>
                {evalMetrics?.overfitting_detected && (
                  <Badge tone="warning">OVERFITTING WARNING</Badge>
                )}
              </div>

              <div className="mt-3 grid grid-cols-3 gap-3 text-xs">
                <div className="rounded-lg border border-[var(--border-subtle)] bg-slate-950/50 p-3">
                  <span className="text-slate-400">Train Accuracy</span>
                  <p className="mt-1 font-mono-num text-base font-semibold text-slate-100">
                    {formatPct(evalMetrics?.train_metrics?.accuracy ?? evalMetrics?.train_accuracy)}
                  </p>
                </div>
                <div className="rounded-lg border border-[var(--border-subtle)] bg-slate-950/50 p-3">
                  <span className="text-slate-400">Eval Accuracy</span>
                  <p className="mt-1 font-mono-num text-base font-semibold text-slate-100">
                    {formatPct(evalMetrics?.val_metrics?.accuracy ?? evalMetrics?.eval_accuracy)}
                  </p>
                </div>
                <div className="rounded-lg border border-[var(--border-subtle)] bg-slate-950/50 p-3">
                  <span className="text-slate-400">Macro F1</span>
                  <p className="mt-1 font-mono-num text-base font-semibold text-sky-300">
                    {formatPct(evalMetrics?.test_metrics?.f1_macro ?? evalMetrics?.eval_f1_macro)}
                  </p>
                </div>
              </div>

              {primarySplit && primarySplit.confusion_matrix?.length > 0 && (
                <div className="mt-4">
                  <h3 className="mb-2 text-xs font-semibold text-slate-300">
                    Confusion Matrix ({primarySplit.split_name} split · {primarySplit.avg_inference_ms.toFixed(2)} ms/sample)
                  </h3>
                  <div className="overflow-x-auto">
                    <table className="w-full border-collapse text-center text-xs font-mono-num">
                      <thead>
                        <tr>
                          <th className="border border-[var(--border-subtle)] bg-slate-950 px-2 py-1 text-left text-slate-400">
                            Actual \ Pred
                          </th>
                          {selectedModel.classes.map((cls) => (
                            <th
                              key={cls}
                              className="border border-[var(--border-subtle)] bg-slate-950 px-2 py-1 text-slate-300"
                            >
                              {cls}
                            </th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {primarySplit.confusion_matrix.map((row, rIdx) => (
                          <tr key={rIdx}>
                            <td className="border border-[var(--border-subtle)] bg-slate-950 px-2 py-1 text-left font-sans text-slate-300">
                              {selectedModel.classes[rIdx] ?? rIdx}
                            </td>
                            {row.map((cell, cIdx) => (
                              <td
                                key={cIdx}
                                className={`border border-[var(--border-subtle)] px-2 py-1 ${
                                  rIdx === cIdx && cell > 0
                                    ? 'bg-sky-500/20 text-sky-200 font-semibold'
                                    : 'text-slate-400'
                                }`}
                              >
                                {cell}
                              </td>
                            ))}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              {models.length >= 2 && (
                <div className="mt-4 border-t border-[var(--border-subtle)] pt-3 text-xs">
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-semibold text-slate-300">Compare With Model</span>
                    <select
                      value={compareModelId}
                      onChange={(e) => setCompareModelId(e.target.value)}
                      className="rounded-lg border border-[var(--border-subtle)] bg-slate-950 px-2.5 py-1 text-slate-200"
                    >
                      <option value="">Select model...</option>
                      {models
                        .filter((m) => m.model_id !== selectedModel.model_id)
                        .map((m) => (
                          <option key={m.model_id} value={m.model_id}>
                            {m.model_name} v{m.version} ({m.algorithm})
                          </option>
                        ))}
                    </select>
                  </div>
                  {compareModel && (
                    <div className="mt-2 grid grid-cols-2 gap-3 rounded-lg bg-slate-950/60 p-2.5 font-mono-num">
                      <div>
                        <span className="font-sans text-slate-400">
                          {selectedModel.model_name} v{selectedModel.version}:{' '}
                        </span>
                        <span className="text-slate-100">
                          Val {formatPct(selectedModel.evaluation_metrics?.val_metrics?.accuracy)} ·
                          Test {formatPct(selectedModel.evaluation_metrics?.test_metrics?.accuracy)}
                        </span>
                      </div>
                      <div>
                        <span className="font-sans text-slate-400">
                          {compareModel.model_name} v{compareModel.version}:{' '}
                        </span>
                        <span className="text-slate-100">
                          Val {formatPct(compareModel.evaluation_metrics?.val_metrics?.accuracy)} ·
                          Test {formatPct(compareModel.evaluation_metrics?.test_metrics?.accuracy)}
                        </span>
                      </div>
                    </div>
                  )}
                </div>
              )}
            </Card>
          )}
        </div>
      </div>
    </div>
  );
};
