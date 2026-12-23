import React, { useCallback, useEffect, useState } from 'react';
import { Brain, Gauge, GitBranch, Layers, Plus, Trash2, Zap } from 'lucide-react';
import { apiClient } from '../../api/client';
import type { IntelligenceState } from '../../types/system';
import { Badge, Button, Card, ErrorBanner } from '../ui/Primitives';

export const IntelligenceView: React.FC<{ onRefreshSystem: () => Promise<void> }> = ({
  onRefreshSystem,
}) => {
  const [state, setState] = useState<IntelligenceState | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [benchBusy, setBenchBusy] = useState(false);

  // Adaptive feedback form
  const [predicted, setPredicted] = useState('closed_fist');
  const [corrected, setCorrected] = useState('open_palm');
  const [consent, setConsent] = useState(false);

  // Automation form
  const [ruleName, setRuleName] = useState('');
  const [seqText, setSeqText] = useState('open_palm, closed_fist');
  const [actionType, setActionType] = useState('notify');
  const [actionParam, setActionParam] = useState('Workflow triggered');

  const loadState = useCallback(async () => {
    try {
      const res = await apiClient.getIntelligenceState();
      setState(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load intelligence state');
    }
  }, []);

  useEffect(() => {
    void loadState();
  }, [loadState]);

  const handleToggleOptIn = async (enabled: boolean) => {
    setError(null);
    try {
      const res = await apiClient.setAdaptiveOptIn(enabled);
      setState(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to update opt-in');
    }
  };

  const handleFeedback = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    try {
      const res = await apiClient.submitAdaptiveFeedback({
        predicted_gesture: predicted,
        corrected_gesture: corrected,
        consent_confirmed: consent,
      });
      setState(res);
      setConsent(false);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to submit adaptive feedback');
    }
  };

  const handleBenchmark = async () => {
    setBenchBusy(true);
    setError(null);
    try {
      await apiClient.runBenchmark(80);
      await loadState();
      await onRefreshSystem();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Benchmark failed');
    } finally {
      setBenchBusy(false);
    }
  };

  const handleAddRule = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!ruleName.trim()) return;
    setError(null);
    try {
      await apiClient.addAutomationRule({
        name: ruleName.trim(),
        sequence: seqText.split(',').map((s) => s.trim()).filter(Boolean),
        action_type: actionType,
        action_param: actionParam,
      });
      setRuleName('');
      await loadState();
      await onRefreshSystem();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to create automation rule');
    }
  };

  return (
    <div className="space-y-5">
      {error && <ErrorBanner message={error} onRetry={loadState} />}

      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        {/* Adaptive Learning */}
        <Card className="lg:col-span-6">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2">
              <Brain className="h-4 w-4 text-[var(--accent-primary)]" />
              <h2 className="text-sm font-semibold text-slate-100">
                Adaptive Learning (Opt-In Only)
              </h2>
            </div>
            <label className="flex items-center gap-2 text-xs text-slate-300">
              <input
                type="checkbox"
                checked={Boolean(state?.adaptive_learning.opt_in_enabled)}
                onChange={(e) => void handleToggleOptIn(e.target.checked)}
              />
              Opt-In Enabled
            </label>
          </div>
          <p className="mt-1 text-xs text-slate-400">
            Adapts per-gesture thresholds only from explicitly confirmed user corrections.
          </p>

          <form onSubmit={(e) => void handleFeedback(e)} className="mt-4 space-y-3 text-xs">
            <div className="grid grid-cols-2 gap-2.5">
              <div>
                <label className="mb-1 block text-slate-400">Predicted Gesture</label>
                <input
                  type="text"
                  value={predicted}
                  onChange={(e) => setPredicted(e.target.value)}
                  className="w-full rounded-lg border border-[var(--border-subtle)] bg-slate-950 px-2.5 py-1.5 text-slate-100"
                />
              </div>
              <div>
                <label className="mb-1 block text-slate-400">Corrected Gesture</label>
                <input
                  type="text"
                  value={corrected}
                  onChange={(e) => setCorrected(e.target.value)}
                  className="w-full rounded-lg border border-[var(--border-subtle)] bg-slate-950 px-2.5 py-1.5 text-slate-100"
                />
              </div>
            </div>

            <label className="flex items-center gap-2 text-slate-300">
              <input
                type="checkbox"
                checked={consent}
                onChange={(e) => setConsent(e.target.checked)}
              />
              I explicitly confirm this correction for threshold adaptation
            </label>

            <Button variant="primary" className="w-full justify-center">
              Record Confirmed Correction
            </Button>
          </form>

          {state && Object.keys(state.adaptive_learning.threshold_offsets).length > 0 && (
            <div className="mt-3 flex flex-wrap gap-1.5">
              {Object.entries(state.adaptive_learning.threshold_offsets).map(([g, off]) => (
                <Badge key={g} tone="info">
                  {g}: {off >= 0 ? `+${off}` : off}
                </Badge>
              ))}
            </div>
          )}
        </Card>

        {/* AI Performance Benchmark + Two-Hand Intelligence */}
        <div className="space-y-5 lg:col-span-6">
          <Card>
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2">
                <Gauge className="h-4 w-4 text-[var(--accent-primary)]" />
                <h2 className="text-sm font-semibold text-slate-100">AI Pipeline Benchmark</h2>
              </div>
              <Button variant="primary" disabled={benchBusy} onClick={() => void handleBenchmark()}>
                <Zap className="h-3.5 w-3.5" />
                {benchBusy ? 'Benchmarking...' : 'Run Benchmark (80 frames)'}
              </Button>
            </div>
            {state?.last_benchmark ? (
              <div className="mt-3 grid grid-cols-3 gap-2.5 text-xs font-mono-num">
                <div className="rounded-lg bg-slate-950/60 p-2.5">
                  <span className="block font-sans text-[10px] text-slate-500">AVG LATENCY</span>
                  <span className="text-sm font-semibold text-slate-100">
                    {state.last_benchmark.avg_latency_ms} ms
                  </span>
                </div>
                <div className="rounded-lg bg-slate-950/60 p-2.5">
                  <span className="block font-sans text-[10px] text-slate-500">THROUGHPUT</span>
                  <span className="text-sm font-semibold text-[var(--accent-primary)]">
                    {state.last_benchmark.estimated_throughput_fps} FPS
                  </span>
                </div>
                <div className="rounded-lg bg-slate-950/60 p-2.5">
                  <span className="block font-sans text-[10px] text-slate-500">NORM VECTORIZED</span>
                  <span className="text-sm font-semibold text-slate-100">
                    {state.last_benchmark.normalization_avg_us} µs
                  </span>
                </div>
              </div>
            ) : (
              <p className="mt-3 text-xs text-slate-400">
                Run the benchmark to measure genuine CPU latency for classifier + intelligence + optimizer.
              </p>
            )}
          </Card>

          <Card>
            <div className="flex items-center gap-2">
              <Layers className="h-4 w-4 text-[var(--accent-primary)]" />
              <h2 className="text-sm font-semibold text-slate-100">Two-Hand Spatial Intelligence</h2>
            </div>
            <div className="mt-3 grid grid-cols-3 gap-2 text-xs">
              <div className="rounded bg-slate-950/50 p-2.5">
                <span className="block text-[10px] text-slate-500">LAYOUT</span>
                <span className="text-slate-200">{state?.two_hand_insight.relative_layout ?? '—'}</span>
              </div>
              <div className="rounded bg-slate-950/50 p-2.5">
                <span className="block text-[10px] text-slate-500">MOTION</span>
                <span className="text-slate-200">{state?.two_hand_insight.motion_relation ?? '—'}</span>
              </div>
              <div className="rounded bg-slate-950/50 p-2.5">
                <span className="block text-[10px] text-slate-500">SHORTCUT</span>
                <span className="text-[var(--accent-primary)]">
                  {state?.two_hand_insight.contextual_shortcut ?? 'none'}
                </span>
              </div>
            </div>
          </Card>
        </div>

        {/* Multi-Step Gesture Automation */}
        <Card className="lg:col-span-12">
          <div className="flex items-center gap-2">
            <GitBranch className="h-4 w-4 text-[var(--accent-primary)]" />
            <h2 className="text-sm font-semibold text-slate-100">
              Safe Multi-Step Gesture Automation
            </h2>
          </div>

          <form
            onSubmit={(e) => void handleAddRule(e)}
            className="mt-3 grid grid-cols-1 gap-2.5 text-xs md:grid-cols-5"
          >
            <input
              type="text"
              required
              placeholder="Rule name..."
              value={ruleName}
              onChange={(e) => setRuleName(e.target.value)}
              className="rounded-lg border border-[var(--border-subtle)] bg-slate-950 px-2.5 py-1.5 text-slate-100"
            />
            <input
              type="text"
              required
              placeholder="Sequence (comma separated)"
              value={seqText}
              onChange={(e) => setSeqText(e.target.value)}
              className="rounded-lg border border-[var(--border-subtle)] bg-slate-950 px-2.5 py-1.5 text-slate-100"
            />
            <select
              value={actionType}
              onChange={(e) => setActionType(e.target.value)}
              className="rounded-lg border border-[var(--border-subtle)] bg-slate-950 px-2.5 py-1.5 text-slate-100"
            >
              <option value="notify">Display Notification</option>
              <option value="switch_mode">Switch Mode</option>
              <option value="isl_confirm_speak">ISL Confirm &amp; Speak</option>
              <option value="gesture_os_disable">Disable Gesture OS</option>
            </select>
            <input
              type="text"
              placeholder="Action parameter..."
              value={actionParam}
              onChange={(e) => setActionParam(e.target.value)}
              className="rounded-lg border border-[var(--border-subtle)] bg-slate-950 px-2.5 py-1.5 text-slate-100"
            />
            <Button variant="primary" className="justify-center">
              <Plus className="h-3.5 w-3.5" /> Add Workflow
            </Button>
          </form>

          {state && state.automation.rules.length > 0 && (
            <div className="mt-3 space-y-1.5 text-xs">
              {state.automation.rules.map((r) => (
                <div
                  key={r.rule_id}
                  className="flex items-center justify-between rounded-lg border border-[var(--border-subtle)] bg-slate-950/40 px-3 py-2"
                >
                  <div>
                    <span className="font-semibold text-slate-100">{r.name}</span>
                    <span className="ml-2 font-mono text-slate-400">
                      [{r.sequence.join(' → ')}] → {r.action_type}
                    </span>
                  </div>
                  <Button
                    variant="danger"
                    onClick={() => void apiClient.deleteAutomationRule(r.rule_id).then(loadState)}
                    className="px-2 py-1 text-xs"
                  >
                    <Trash2 className="h-3 w-3" />
                  </Button>
                </div>
              ))}
            </div>
          )}
        </Card>
      </div>
    </div>
  );
};
