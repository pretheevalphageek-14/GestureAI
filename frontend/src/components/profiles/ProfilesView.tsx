import React, { useCallback, useEffect, useState } from 'react';
import { CheckCircle2, Plus, Trash2, User } from 'lucide-react';
import { apiClient } from '../../api/client';
import { useTheme } from '../../themes/ThemeContext';
import { THEME_LIST, THEME_REGISTRY, type ThemeId } from '../../themes/themeRegistry';
import type { UserProfileItem } from '../../types/system';
import { Badge, Button, Card, ErrorBanner } from '../ui/Primitives';

interface ProfilesViewProps {
  onRefreshSystem: () => Promise<void>;
}

export const ProfilesView: React.FC<ProfilesViewProps> = ({ onRefreshSystem }) => {
  const { setThemeId } = useTheme();
  const [profiles, setProfiles] = useState<UserProfileItem[]>([]);
  const [activeId, setActiveId] = useState<string>('prof_default');
  const [error, setError] = useState<string | null>(null);

  const [name, setName] = useState('');
  const [preferredHand, setPreferredHand] = useState('right');
  const [sensitivity, setSensitivity] = useState(1.2);
  const [threshold, setThreshold] = useState(0.7);
  const [cameraIndex, setCameraIndex] = useState(0);
  const [profileTheme, setProfileTheme] = useState<ThemeId>('snowline');

  const loadProfiles = useCallback(async () => {
    try {
      const res = await apiClient.listProfiles();
      setProfiles(res.items);
      setActiveId(res.active_profile_id);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load profiles');
    }
  }, []);

  useEffect(() => {
    void loadProfiles();
  }, [loadProfiles]);

  const handleCreate = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!name.trim()) return;
    setError(null);
    try {
      await apiClient.createProfile({
        name: name.trim(),
        preferred_hand: preferredHand,
        cursor_sensitivity: sensitivity,
        recognition_threshold: threshold,
        theme: profileTheme,
        camera_index: cameraIndex,
      });
      setName('');
      await loadProfiles();
      await onRefreshSystem();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to create profile');
    }
  };

  const handleActivate = async (profileId: string) => {
    setError(null);
    try {
      const activated = await apiClient.activateProfile(profileId);
      if (activated.theme && activated.theme in THEME_REGISTRY) {
        setThemeId(activated.theme as ThemeId);
      }
      await loadProfiles();
      await onRefreshSystem();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to switch profile');
    }
  };

  const handleDelete = async (profileId: string) => {
    setError(null);
    try {
      await apiClient.deleteProfile(profileId);
      await loadProfiles();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to delete profile');
    }
  };

  return (
    <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
      {error && (
        <div className="lg:col-span-12">
          <ErrorBanner message={error} onRetry={loadProfiles} />
        </div>
      )}

      <Card className="lg:col-span-7">
        <h2 className="text-sm font-semibold text-slate-100">Saved User Profiles</h2>
        <p className="text-xs text-slate-400">
          Persistent calibration, handedness, and cursor sensitivity presets
        </p>

        <div className="mt-4 space-y-2.5">
          {profiles.map((p) => {
            const isActive = p.profile_id === activeId;
            return (
              <div
                key={p.profile_id}
                className={`flex flex-wrap items-center justify-between gap-3 rounded-lg border p-3 ${
                  isActive
                    ? 'border-sky-500/60 bg-sky-500/10'
                    : 'border-[var(--border-subtle)] bg-slate-950/40'
                }`}
              >
                <div className="flex items-center gap-3">
                  <User className="h-4 w-4 text-sky-400" />
                  <div>
                    <div className="flex items-center gap-2">
                      <span className="text-sm font-semibold text-slate-100">{p.name}</span>
                      {isActive && (
                        <Badge tone="success">
                          <CheckCircle2 className="mr-1 h-3 w-3" /> ACTIVE
                        </Badge>
                      )}
                    </div>
                    <p className="text-xs text-slate-400 font-mono-num">
                      Hand: {p.preferred_hand} · Sensitivity: {p.cursor_sensitivity}x · Camera{' '}
                      {p.camera_index}
                    </p>
                  </div>
                </div>
                <div className="flex items-center gap-2">
                  {!isActive && (
                    <Button
                      variant="primary"
                      onClick={() => void handleActivate(p.profile_id)}
                      className="px-2.5 py-1 text-xs"
                    >
                      Activate
                    </Button>
                  )}
                  {p.profile_id !== 'prof_default' && (
                    <Button
                      variant="danger"
                      onClick={() => void handleDelete(p.profile_id)}
                      className="px-2 py-1 text-xs"
                    >
                      <Trash2 className="h-3 w-3" />
                    </Button>
                  )}
                </div>
              </div>
            );
          })}
        </div>
      </Card>

      <Card className="lg:col-span-5">
        <h2 className="text-sm font-semibold text-slate-100">Create Profile</h2>
        <form onSubmit={(e) => void handleCreate(e)} className="mt-4 space-y-3 text-xs">
          <div>
            <label className="mb-1 block text-slate-400">Profile Name</label>
            <input
              type="text"
              required
              value={name}
              onChange={(e) => setName(e.target.value)}
              placeholder="e.g. Presentation Mode"
              className="w-full rounded-lg border border-[var(--border-subtle)] bg-slate-950 px-3 py-2 text-slate-100"
            />
          </div>

          <div className="grid grid-cols-2 gap-2.5">
            <div>
              <label className="mb-1 block text-slate-400">Preferred Hand</label>
              <select
                value={preferredHand}
                onChange={(e) => setPreferredHand(e.target.value)}
                className="w-full rounded-lg border border-[var(--border-subtle)] bg-slate-950 px-2.5 py-2 text-slate-100"
              >
                <option value="right">Right</option>
                <option value="left">Left</option>
                <option value="both">Both</option>
              </select>
            </div>
            <div>
              <label className="mb-1 block text-slate-400">Profile Theme</label>
              <select
                value={profileTheme}
                onChange={(e) => setProfileTheme(e.target.value as ThemeId)}
                className="w-full rounded-lg border border-[var(--border-subtle)] bg-slate-950 px-2.5 py-2 text-slate-100"
              >
                {THEME_LIST.map((t) => (
                  <option key={t.id} value={t.id}>
                    {t.name}
                  </option>
                ))}
              </select>
            </div>
          </div>

          <div>
            <label className="mb-1 block text-slate-400">Camera Index</label>
            <input
              type="number"
              min={0}
              value={cameraIndex}
              onChange={(e) => setCameraIndex(Number(e.target.value))}
              className="w-full rounded-lg border border-[var(--border-subtle)] bg-slate-950 px-2.5 py-2 font-mono-num text-slate-100"
            />
          </div>

          <div className="grid grid-cols-2 gap-2.5">
            <div>
              <label className="mb-1 block text-slate-400">Cursor Sensitivity</label>
              <input
                type="number"
                step={0.1}
                min={0.3}
                max={3.0}
                value={sensitivity}
                onChange={(e) => setSensitivity(Number(e.target.value))}
                className="w-full rounded-lg border border-[var(--border-subtle)] bg-slate-950 px-2.5 py-2 font-mono-num text-slate-100"
              />
            </div>
            <div>
              <label className="mb-1 block text-slate-400">Confidence Threshold</label>
              <input
                type="number"
                step={0.05}
                min={0.3}
                max={0.95}
                value={threshold}
                onChange={(e) => setThreshold(Number(e.target.value))}
                className="w-full rounded-lg border border-[var(--border-subtle)] bg-slate-950 px-2.5 py-2 font-mono-num text-slate-100"
              />
            </div>
          </div>

          <Button variant="primary" className="w-full justify-center">
            <Plus className="h-3.5 w-3.5" /> Create Profile
          </Button>
        </form>
      </Card>
    </div>
  );
};
