import React, { useCallback, useEffect, useState } from 'react';
import { Archive, Database, FileText, RefreshCw, RotateCcw, Save, ShieldCheck } from 'lucide-react';
import { apiClient } from '../../api/client';
import type { AppSettings } from '../../types/system';
import { Badge, Button, Card, ErrorBanner } from '../ui/Primitives';
import { ThemeCustomizerCard } from './ThemeCustomizerCard';

interface SettingsViewProps {
  onRefreshSystem: () => Promise<void>;
}

export const SettingsView: React.FC<SettingsViewProps> = ({ onRefreshSystem }) => {
  const [settings, setSettings] = useState<AppSettings | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [savedNotice, setSavedNotice] = useState(false);
  const [sysNotice, setSysNotice] = useState<string | null>(null);
  const [dbHealthy, setDbHealthy] = useState<boolean | null>(null);

  const loadSettings = useCallback(async () => {
    try {
      const data = await apiClient.getSettings();
      setSettings(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load settings');
    }
  }, []);

  useEffect(() => {
    void loadSettings();
  }, [loadSettings]);

  const handleSave = async () => {
    if (!settings) return;
    setError(null);
    try {
      const updated = await apiClient.updateSettings(settings);
      setSettings(updated);
      setSavedNotice(true);
      window.setTimeout(() => setSavedNotice(false), 2000);
      await onRefreshSystem();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to save settings');
    }
  };

  const handleReset = async () => {
    setError(null);
    try {
      const reset = await apiClient.resetSettings();
      setSettings(reset);
      await onRefreshSystem();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to reset settings');
    }
  };

  if (error) return <ErrorBanner message={error} onRetry={loadSettings} />;
  if (!settings) return null;

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-sm font-semibold text-slate-100">System Configuration</h2>
          <p className="text-xs text-slate-400">
            {settings.general.app_name} {settings.general.version}
          </p>
        </div>
        <div className="flex items-center gap-2">
          {savedNotice && <Badge tone="success">SAVED</Badge>}
          <Button variant="secondary" onClick={() => void handleReset()}>
            <RotateCcw className="h-3.5 w-3.5" /> Reset Defaults
          </Button>
          <Button variant="primary" onClick={() => void handleSave()}>
            <Save className="h-3.5 w-3.5" /> Save Settings
          </Button>
        </div>
      </div>

      <ThemeCustomizerCard />

      <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
        <Card>
          <h3 className="text-sm font-semibold text-slate-100">Camera Settings</h3>
          <div className="mt-3 grid grid-cols-2 gap-3 text-xs">
            <div>
              <label className="mb-1 block text-slate-400">Device Index</label>
              <input
                type="number"
                min={0}
                value={settings.camera.device_index}
                onChange={(e) =>
                  setSettings({
                    ...settings,
                    camera: { ...settings.camera, device_index: Number(e.target.value) },
                  })
                }
                className="w-full rounded-lg border border-[var(--border-subtle)] bg-slate-950 px-2.5 py-1.5 font-mono-num text-slate-100"
              />
            </div>
            <div>
              <label className="mb-1 block text-slate-400">Target FPS</label>
              <input
                type="number"
                min={10}
                max={120}
                value={settings.camera.fps}
                onChange={(e) =>
                  setSettings({
                    ...settings,
                    camera: { ...settings.camera, fps: Number(e.target.value) },
                  })
                }
                className="w-full rounded-lg border border-[var(--border-subtle)] bg-slate-950 px-2.5 py-1.5 font-mono-num text-slate-100"
              />
            </div>
            <div>
              <label className="mb-1 block text-slate-400">Width</label>
              <input
                type="number"
                value={settings.camera.width}
                onChange={(e) =>
                  setSettings({
                    ...settings,
                    camera: { ...settings.camera, width: Number(e.target.value) },
                  })
                }
                className="w-full rounded-lg border border-[var(--border-subtle)] bg-slate-950 px-2.5 py-1.5 font-mono-num text-slate-100"
              />
            </div>
            <div>
              <label className="mb-1 block text-slate-400">Height</label>
              <input
                type="number"
                value={settings.camera.height}
                onChange={(e) =>
                  setSettings({
                    ...settings,
                    camera: { ...settings.camera, height: Number(e.target.value) },
                  })
                }
                className="w-full rounded-lg border border-[var(--border-subtle)] bg-slate-950 px-2.5 py-1.5 font-mono-num text-slate-100"
              />
            </div>
          </div>
        </Card>

        <Card>
          <h3 className="text-sm font-semibold text-slate-100">Recognition &amp; Audio</h3>
          <div className="mt-3 space-y-3 text-xs">
            <div className="grid grid-cols-2 gap-3">
              <div>
                <label className="mb-1 block text-slate-400">Static Confidence</label>
                <input
                  type="number"
                  step={0.05}
                  min={0.3}
                  max={0.95}
                  value={settings.recognition.static_confidence_threshold}
                  onChange={(e) =>
                    setSettings({
                      ...settings,
                      recognition: {
                        ...settings.recognition,
                        static_confidence_threshold: Number(e.target.value),
                      },
                    })
                  }
                  className="w-full rounded-lg border border-[var(--border-subtle)] bg-slate-950 px-2.5 py-1.5 font-mono-num text-slate-100"
                />
              </div>
              <div>
                <label className="mb-1 block text-slate-400">Smoothing Window</label>
                <input
                  type="number"
                  min={1}
                  max={15}
                  value={settings.recognition.smoothing_window}
                  onChange={(e) =>
                    setSettings({
                      ...settings,
                      recognition: {
                        ...settings.recognition,
                        smoothing_window: Number(e.target.value),
                      },
                    })
                  }
                  className="w-full rounded-lg border border-[var(--border-subtle)] bg-slate-950 px-2.5 py-1.5 font-mono-num text-slate-100"
                />
              </div>
            </div>

            <label className="flex items-center justify-between pt-1 text-slate-200">
              <span>Auto-speak confirmed ISL sentences (Offline TTS)</span>
              <input
                type="checkbox"
                checked={settings.isl.auto_speak_on_confirm}
                onChange={(e) =>
                  setSettings({
                    ...settings,
                    isl: { ...settings.isl, auto_speak_on_confirm: e.target.checked },
                  })
                }
              />
            </label>
          </div>
        </Card>

        <Card className="lg:col-span-2">
          <div className="flex items-center gap-2">
            <ShieldCheck className="h-4 w-4 text-emerald-400" />
            <h3 className="text-sm font-semibold text-slate-100">Privacy &amp; Local Storage</h3>
          </div>
          <div className="mt-3 grid grid-cols-1 gap-2 text-xs text-slate-400 sm:grid-cols-3">
            <div className="rounded-lg bg-slate-950/60 p-3">
              <span className="block text-[10px] text-slate-500">DATASETS DIRECTORY</span>
              <span className="font-mono text-slate-200">{settings.storage.datasets_dir}</span>
            </div>
            <div className="rounded-lg bg-slate-950/60 p-3">
              <span className="block text-[10px] text-slate-500">MODELS DIRECTORY</span>
              <span className="font-mono text-slate-200">{settings.storage.models_dir}</span>
            </div>
            <div className="rounded-lg bg-slate-950/60 p-3">
              <span className="block text-[10px] text-slate-500">PROCESSING MODE</span>
              <span className="text-emerald-300">100% Local · No Cloud Upload</span>
            </div>
          </div>

          <div className="mt-4 flex flex-wrap items-center gap-2 border-t border-[var(--border-subtle)] pt-3">
            <Button
              variant="secondary"
              onClick={() =>
                void apiClient
                  .getDbHealth()
                  .then((h) => {
                    const ok = h.studio.healthy && h.isl.healthy;
                    setDbHealthy(ok);
                    setSysNotice(
                      `SQLite Integrity: Studio=${h.studio.integrity} (v${h.studio.schema_version}), ISL=${h.isl.integrity} (v${h.isl.schema_version})`
                    );
                  })
                  .catch((e) => setError(e instanceof Error ? e.message : 'DB check failed'))
              }
            >
              <Database className="h-3.5 w-3.5" /> Check DB Integrity
            </Button>
            <Button
              variant="secondary"
              onClick={() =>
                void apiClient
                  .createBackup()
                  .then((b) => setSysNotice(`Backup created: ${b.backup_path} (${b.file_count} files)`))
                  .catch((e) => setError(e instanceof Error ? e.message : 'Backup failed'))
              }
            >
              <Archive className="h-3.5 w-3.5" /> Create Backup (.zip)
            </Button>
            <Button
              variant="secondary"
              onClick={() =>
                void apiClient
                  .exportDiagnostics()
                  .then((d) => setSysNotice(`Sanitized diagnostics saved: ${d.diagnostic_path}`))
                  .catch((e) => setError(e instanceof Error ? e.message : 'Diagnostics export failed'))
              }
            >
              <FileText className="h-3.5 w-3.5" /> Export Diagnostics
            </Button>
            <Button
              variant="secondary"
              onClick={() =>
                void apiClient
                  .checkUpdates()
                  .then((u) =>
                    setSysNotice(
                      u.update_available
                        ? `Update available: ${u.latest_version}`
                        : `Up to date (${u.current_version})`
                    )
                  )
                  .catch((e) => setError(e instanceof Error ? e.message : 'Update check failed'))
              }
            >
              <RefreshCw className="h-3.5 w-3.5" /> Check Updates
            </Button>
            {dbHealthy !== null && (
              <Badge tone={dbHealthy ? 'success' : 'danger'}>
                {dbHealthy ? 'DB HEALTHY' : 'DB ISSUE'}
              </Badge>
            )}
          </div>
          {sysNotice && <p className="mt-2 font-mono text-[11px] text-sky-300">{sysNotice}</p>}
        </Card>
      </div>
    </div>
  );
};
