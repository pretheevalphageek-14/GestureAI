import React, { useCallback, useEffect, useState } from 'react';
import {
  Camera,
  Check,
  Edit3,
  Plus,
  Search,
  Square,
  Trash2,
  Video,
  X,
} from 'lucide-react';
import { apiClient } from '../../api/client';
import type {
  CustomGestureItem,
  DatasetSampleItem,
  DatasetStats,
  GestureCategoryId,
  RecordingStatus,
  SystemStatus,
} from '../../types/system';
import { Badge, Button, Card, EmptyState, ErrorBanner } from '../ui/Primitives';

interface CustomGestureStudioViewProps {
  status: SystemStatus;
  onRefreshSystem: () => Promise<void>;
}

const CATEGORIES: { id: GestureCategoryId; label: string }[] = [
  { id: 'static_single_hand', label: 'Static · Single Hand' },
  { id: 'dynamic_single_hand', label: 'Dynamic · Single Hand' },
  { id: 'static_dual_hand', label: 'Static · Dual Hand' },
  { id: 'dynamic_dual_hand', label: 'Dynamic · Dual Hand' },
];

export const CustomGestureStudioView: React.FC<CustomGestureStudioViewProps> = ({
  status,
  onRefreshSystem,
}) => {
  const [gestures, setGestures] = useState<CustomGestureItem[]>([]);
  const [samples, setSamples] = useState<DatasetSampleItem[]>([]);
  const [stats, setStats] = useState<DatasetStats | null>(null);
  const [selectedId, setSelectedId] = useState<string | null>(null);

  const [search, setSearch] = useState('');
  const [categoryFilter, setCategoryFilter] = useState('');
  const [error, setError] = useState<string | null>(null);

  // Create/Edit form state
  const [editingId, setEditingId] = useState<string | null>(null);
  const [formName, setFormName] = useState('');
  const [formCategory, setFormCategory] = useState<GestureCategoryId>('static_single_hand');
  const [formHandedness, setFormHandedness] = useState('either');
  const [formDesc, setFormDesc] = useState('');
  const [saving, setSaving] = useState(false);

  // Recording state
  const [durationSec, setDurationSec] = useState(2.0);
  const [recStatus, setRecStatus] = useState<RecordingStatus>({ status: 'idle' });

  const loadStudioData = useCallback(async () => {
    try {
      const [gRes, sRes] = await Promise.all([
        apiClient.listStudioGestures(categoryFilter || undefined, search || undefined),
        apiClient.listStudioSamples(selectedId ?? undefined),
      ]);
      setGestures(gRes.items);
      setSamples(sRes.items);
      setStats(sRes.stats);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load Studio data');
    }
  }, [categoryFilter, search, selectedId]);

  useEffect(() => {
    void loadStudioData();
  }, [loadStudioData]);

  useEffect(() => {
    if (recStatus.status !== 'recording') return;
    const timer = window.setInterval(async () => {
      try {
        const st = await apiClient.getRecordingStatus();
        setRecStatus(st);
        if (st.status !== 'recording') {
          await loadStudioData();
          await onRefreshSystem();
        }
      } catch {
        // ignore transient polling error
      }
    }, 350);
    return () => window.clearInterval(timer);
  }, [recStatus.status, loadStudioData, onRefreshSystem]);

  const resetForm = () => {
    setEditingId(null);
    setFormName('');
    setFormCategory('static_single_hand');
    setFormHandedness('either');
    setFormDesc('');
  };

  const handleSubmitForm = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!formName.trim()) return;
    setSaving(true);
    setError(null);
    try {
      if (editingId) {
        await apiClient.updateStudioGesture(editingId, {
          name: formName.trim(),
          description: formDesc.trim(),
          handedness: formHandedness,
        });
      } else {
        const created = await apiClient.createStudioGesture({
          name: formName.trim(),
          category: formCategory,
          description: formDesc.trim(),
          handedness: formCategory.includes('dual') ? 'both' : formHandedness,
        });
        setSelectedId(created.gesture_id);
      }
      resetForm();
      await loadStudioData();
      await onRefreshSystem();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to save gesture');
    } finally {
      setSaving(false);
    }
  };

  const handleStartEdit = (g: CustomGestureItem) => {
    setEditingId(g.gesture_id);
    setFormName(g.name);
    setFormCategory(g.category);
    setFormHandedness(g.handedness);
    setFormDesc(g.description);
  };

  const handleDeleteGesture = async (gestureId: string) => {
    setError(null);
    try {
      await apiClient.deleteStudioGesture(gestureId);
      if (selectedId === gestureId) setSelectedId(null);
      await loadStudioData();
      await onRefreshSystem();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to delete gesture');
    }
  };

  const handleDeleteSample = async (sampleId: string) => {
    setError(null);
    try {
      await apiClient.deleteStudioSample(sampleId);
      await loadStudioData();
      await onRefreshSystem();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to delete sample');
    }
  };

  const handleRecordSample = async () => {
    if (!selectedId) return;
    setError(null);
    try {
      const st = await apiClient.startRecording(selectedId, durationSec);
      setRecStatus(st);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to start recording');
    }
  };

  const handleCancelRecording = async () => {
    try {
      const st = await apiClient.cancelRecording();
      setRecStatus(st);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to cancel recording');
    }
  };

  const selectedGesture = gestures.find((g) => g.gesture_id === selectedId) ?? null;
  const cameraRunning = status.camera_status === 'RUNNING';

  return (
    <div className="space-y-5">
      {error && <ErrorBanner message={error} onRetry={loadStudioData} />}

      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        {/* Left 7 columns: Gesture Library + Search/Filter */}
        <div className="space-y-5 lg:col-span-7">
          <Card>
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h2 className="text-sm font-semibold text-slate-100">Custom Gesture Library</h2>
                <p className="text-xs text-slate-400">
                  {gestures.length} gesture(s) · {stats?.total_samples ?? 0} total dataset samples
                </p>
              </div>
              <div className="flex flex-wrap items-center gap-2">
                <div className="relative">
                  <Search className="pointer-events-none absolute left-2.5 top-2 h-3.5 w-3.5 text-slate-500" />
                  <input
                    type="text"
                    placeholder="Search gestures..."
                    value={search}
                    onChange={(e) => setSearch(e.target.value)}
                    className="rounded-lg border border-[var(--border-subtle)] bg-slate-950 py-1.5 pl-8 pr-3 text-xs text-slate-200 placeholder:text-slate-500"
                  />
                </div>
                <select
                  aria-label="Filter by category"
                  value={categoryFilter}
                  onChange={(e) => setCategoryFilter(e.target.value)}
                  className="rounded-lg border border-[var(--border-subtle)] bg-slate-950 px-2.5 py-1.5 text-xs text-slate-200"
                >
                  <option value="">All Categories</option>
                  {CATEGORIES.map((c) => (
                    <option key={c.id} value={c.id}>
                      {c.label}
                    </option>
                  ))}
                </select>
              </div>
            </div>

            <div className="mt-4 space-y-2.5">
              {gestures.length === 0 ? (
                <EmptyState
                  title="No custom gestures found"
                  description="Create your first single-hand or dual-hand gesture using the form."
                />
              ) : (
                gestures.map((g) => {
                  const isSelected = selectedId === g.gesture_id;
                  return (
                    <div
                      key={g.gesture_id}
                      onClick={() => setSelectedId(g.gesture_id)}
                      className={`cursor-pointer rounded-lg border p-3 transition-colors ${
                        isSelected
                          ? 'border-sky-500/60 bg-sky-500/10'
                          : 'border-[var(--border-subtle)] bg-slate-950/40 hover:border-slate-700'
                      }`}
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div className="flex items-center gap-2">
                          <span className="text-sm font-semibold text-slate-100">{g.name}</span>
                          <Badge tone={g.gesture_type === 'dynamic' ? 'info' : 'neutral'}>
                            {g.gesture_type}
                          </Badge>
                          <Badge tone={g.hand_mode === 'dual_hand' ? 'warning' : 'neutral'}>
                            {g.hand_mode === 'dual_hand' ? 'dual-hand' : g.handedness}
                          </Badge>
                        </div>
                        <div className="flex items-center gap-1.5">
                          <Badge tone={g.sample_count > 0 ? 'success' : 'neutral'}>
                            {g.sample_count} samples
                          </Badge>
                          <Button
                            variant="secondary"
                            onClick={() => handleStartEdit(g)}
                            className="px-2 py-1 text-xs"
                          >
                            <Edit3 className="h-3 w-3" />
                          </Button>
                          <Button
                            variant="danger"
                            onClick={() => void handleDeleteGesture(g.gesture_id)}
                            className="px-2 py-1 text-xs"
                          >
                            <Trash2 className="h-3 w-3" />
                          </Button>
                        </div>
                      </div>
                      {g.description && (
                        <p className="mt-1 text-xs text-slate-400">{g.description}</p>
                      )}
                    </div>
                  );
                })
              )}
            </div>
          </Card>

          {/* Dataset Samples & Recording History */}
          <Card>
            <div className="flex items-center justify-between">
              <div>
                <h2 className="text-sm font-semibold text-slate-100">
                  Recorded Samples {selectedGesture ? `· ${selectedGesture.name}` : '(All)'}
                </h2>
                <p className="text-xs text-slate-400">
                  Sessions: {stats?.session_count ?? 0} · Validated landmark recordings
                </p>
              </div>
              {selectedId && (
                <Button variant="secondary" onClick={() => setSelectedId(null)} className="text-xs">
                  Show All
                </Button>
              )}
            </div>

            <div className="mt-3 max-h-64 space-y-2 overflow-y-auto pr-1">
              {samples.length === 0 ? (
                <p className="py-6 text-center text-xs text-slate-500">
                  No recorded samples yet. Select a gesture and record from the webcam.
                </p>
              ) : (
                samples.map((s) => (
                  <div
                    key={s.sample_id}
                    className="flex items-center justify-between rounded-lg border border-[var(--border-subtle)] bg-slate-950/40 px-3 py-2 text-xs"
                  >
                    <div>
                      <span className="font-medium text-slate-200">{s.gesture_label}</span>
                      <span className="ml-2 font-mono-num text-slate-400">
                        {s.frame_count} frames · {s.duration_sec.toFixed(1)}s · {s.handedness}
                      </span>
                    </div>
                    <Button
                      variant="secondary"
                      onClick={() => void handleDeleteSample(s.sample_id)}
                      className="px-2 py-1 text-xs"
                    >
                      <Trash2 className="h-3 w-3" />
                    </Button>
                  </div>
                ))
              )}
            </div>
          </Card>
        </div>

        {/* Right 5 columns: Create/Edit Gesture + Recording Studio */}
        <div className="space-y-5 lg:col-span-5">
          <Card>
            <div className="flex items-center justify-between">
              <h2 className="text-sm font-semibold text-slate-100">
                {editingId ? 'Edit Custom Gesture' : 'Create Custom Gesture'}
              </h2>
              {editingId && (
                <Button variant="secondary" onClick={resetForm} className="px-2 py-1 text-xs">
                  <X className="h-3 w-3" />
                  Cancel
                </Button>
              )}
            </div>

            <form onSubmit={(e) => void handleSubmitForm(e)} className="mt-3 space-y-3 text-xs">
              <div>
                <label className="mb-1 block text-slate-400">Gesture Name</label>
                <input
                  type="text"
                  required
                  value={formName}
                  onChange={(e) => setFormName(e.target.value)}
                  placeholder="e.g. wave_left or zoom_pinch"
                  className="w-full rounded-lg border border-[var(--border-subtle)] bg-slate-950 px-3 py-2 text-slate-100"
                />
              </div>

              <div className="grid grid-cols-2 gap-2.5">
                <div>
                  <label className="mb-1 block text-slate-400">Category</label>
                  <select
                    value={formCategory}
                    disabled={Boolean(editingId)}
                    onChange={(e) => setFormCategory(e.target.value as GestureCategoryId)}
                    className="w-full rounded-lg border border-[var(--border-subtle)] bg-slate-950 px-2.5 py-2 text-slate-100 disabled:opacity-50"
                  >
                    {CATEGORIES.map((c) => (
                      <option key={c.id} value={c.id}>
                        {c.label}
                      </option>
                    ))}
                  </select>
                </div>

                <div>
                  <label className="mb-1 block text-slate-400">Handedness</label>
                  <select
                    value={formCategory.includes('dual') ? 'both' : formHandedness}
                    disabled={formCategory.includes('dual')}
                    onChange={(e) => setFormHandedness(e.target.value)}
                    className="w-full rounded-lg border border-[var(--border-subtle)] bg-slate-950 px-2.5 py-2 text-slate-100 disabled:opacity-50"
                  >
                    <option value="either">Either Hand</option>
                    <option value="left">Left Hand</option>
                    <option value="right">Right Hand</option>
                    <option value="both">Both Hands</option>
                  </select>
                </div>
              </div>

              <div>
                <label className="mb-1 block text-slate-400">Description</label>
                <textarea
                  rows={2}
                  value={formDesc}
                  onChange={(e) => setFormDesc(e.target.value)}
                  placeholder="Describe hand pose or movement..."
                  className="w-full rounded-lg border border-[var(--border-subtle)] bg-slate-950 px-3 py-2 text-slate-100"
                />
              </div>

              <Button variant="primary" disabled={saving} className="w-full justify-center">
                {editingId ? <Check className="h-3.5 w-3.5" /> : <Plus className="h-3.5 w-3.5" />}
                {editingId ? 'Save Changes' : 'Create Gesture'}
              </Button>
            </form>
          </Card>

          <Card>
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2">
                <Video className="h-4 w-4 text-sky-400" />
                <h2 className="text-sm font-semibold text-slate-100">Sample Recording Studio</h2>
              </div>
              <Badge tone={cameraRunning ? 'success' : 'warning'}>
                {cameraRunning ? 'CAMERA READY' : 'CAMERA STOPPED'}
              </Badge>
            </div>

            <div className="mt-3 space-y-3 text-xs">
              <div className="rounded-lg border border-[var(--border-subtle)] bg-slate-950/50 p-3">
                <span className="text-slate-400">Target Gesture: </span>
                <span className="font-semibold text-slate-100">
                  {selectedGesture ? selectedGesture.name : 'Select a gesture from the library'}
                </span>
              </div>

              <div className="flex items-center justify-between gap-3">
                <label className="text-slate-400">Sample Duration (sec)</label>
                <input
                  type="number"
                  min={0.5}
                  max={10}
                  step={0.5}
                  value={durationSec}
                  onChange={(e) => setDurationSec(Number(e.target.value))}
                  className="w-24 rounded-lg border border-[var(--border-subtle)] bg-slate-950 px-2.5 py-1.5 text-right font-mono-num text-slate-100"
                />
              </div>

              {recStatus.status !== 'idle' && (
                <div className="rounded-lg border border-sky-500/30 bg-sky-500/10 px-3 py-2 text-sky-200">
                  Status: <span className="font-semibold uppercase">{recStatus.status}</span>
                  {recStatus.elapsed_sec !== undefined && recStatus.duration_sec !== undefined && (
                    <span className="ml-2 font-mono-num">
                      ({recStatus.elapsed_sec}s / {recStatus.duration_sec}s)
                    </span>
                  )}
                  {recStatus.reason && <p className="mt-1 text-amber-300">{recStatus.reason}</p>}
                </div>
              )}

              <div className="flex gap-2">
                {!cameraRunning ? (
                  <Button
                    variant="secondary"
                    onClick={() => void apiClient.startLive(0, 'studio').then(onRefreshSystem)}
                    className="w-full justify-center"
                  >
                    <Camera className="h-3.5 w-3.5" />
                    Start Camera for Recording
                  </Button>
                ) : recStatus.status === 'recording' ? (
                  <Button
                    variant="danger"
                    onClick={() => void handleCancelRecording()}
                    className="w-full justify-center"
                  >
                    <Square className="h-3.5 w-3.5" />
                    Cancel Recording
                  </Button>
                ) : (
                  <Button
                    variant="primary"
                    disabled={!selectedGesture}
                    onClick={() => void handleRecordSample()}
                    className="w-full justify-center"
                  >
                    <Video className="h-3.5 w-3.5" />
                    Record Sample ({durationSec}s)
                  </Button>
                )}
              </div>
            </div>
          </Card>
        </div>
      </div>
    </div>
  );
};
