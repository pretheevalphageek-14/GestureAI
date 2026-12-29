import { useCallback, useEffect, useState } from 'react';
import { apiClient, setLaunchToken } from './api/client';
import { AnalyticsView } from './components/analytics/AnalyticsView';
import { OverviewDashboard } from './components/dashboard/OverviewDashboard';
import { GestureOSView } from './components/gesture-os/GestureOSView';
import { HoloDeskView } from './components/holodesk/HoloDeskView';
import { IntelligenceView } from './components/intelligence/IntelligenceView';
import { ISLWorkspaceView } from './components/isl/ISLWorkspaceView';
import { DynamicBackdrop } from './components/layout/DynamicBackdrop';
import { Header } from './components/layout/Header';
import { NotificationsDrawer } from './components/layout/NotificationsDrawer';
import { Sidebar } from './components/layout/Sidebar';
import { LiveRecognitionView } from './components/live/LiveRecognitionView';
import { ModelsTrainingView } from './components/models/ModelsTrainingView';
import { ProfilesView } from './components/profiles/ProfilesView';
import { SettingsView } from './components/settings/SettingsView';
import { CustomGestureStudioView } from './components/studio/CustomGestureStudioView';
import { ErrorBanner, LoadingState } from './components/ui/Primitives';
import type { NavRoute, NotificationItem, RecognitionMode, SystemStatus } from './types/system';

const ROUTE_TITLES: Record<NavRoute, string> = {
  overview: 'Command Center Overview',
  'holo-desk': 'JARVIS Holo Desk',
  live: 'Live Gesture Recognition',
  studio: 'Custom Gesture Studio',
  models: 'Models & Training',
  isl: 'ISL Sign Language Translator',
  'gesture-os': 'Gesture OS Control Center',
  intelligence: 'AI Intelligence & Automation',
  analytics: 'Analytics & Performance',
  profiles: 'User Profiles',
  settings: 'Settings & Configuration',
};

export function App() {
  const [route, setRoute] = useState<NavRoute>('overview');
  const [collapsed, setCollapsed] = useState(false);
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [status, setStatus] = useState<SystemStatus | null>(null);
  const [notifications, setNotifications] = useState<NotificationItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [devTokenInput, setDevTokenInput] = useState('');

  const refresh = useCallback(async () => {
    try {
      setError(null);
      const [st, ntf] = await Promise.all([
        apiClient.getStatus(),
        apiClient.getNotifications(),
      ]);
      setStatus(st);
      setNotifications(ntf.items);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to reach GestureAI API');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void refresh();
    const intervalMs = route === 'live' || route === 'isl' ? 750 : 3000;
    const timer = window.setInterval(() => {
      void refresh();
    }, intervalMs);
    return () => window.clearInterval(timer);
  }, [refresh, route]);

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape' && drawerOpen) {
        setDrawerOpen(false);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [drawerOpen]);

  const handleEmergencyStop = async () => {
    try {
      await apiClient.triggerEmergencyStop();
      await refresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Emergency stop failed');
    }
  };

  const handleSwitchMode = async (mode: RecognitionMode) => {
    try {
      await apiClient.setMode(mode);
      await refresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Mode switch failed');
    }
  };

  const handleClearNotifications = async () => {
    try {
      await apiClient.clearNotifications();
      await refresh();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Unable to clear notifications');
    }
  };

  return (
    <div className="relative flex h-screen w-screen overflow-hidden bg-[var(--bg-canvas)] text-[var(--text-primary)]">
      <DynamicBackdrop />
      <div className="relative z-10 flex h-full w-full overflow-hidden">
      <Sidebar
        activeRoute={route}
        onSelect={setRoute}
        collapsed={collapsed}
        onToggleCollapse={() => setCollapsed((c) => !c)}
      />

      <div className="flex flex-1 flex-col overflow-hidden">
        <Header
          title={ROUTE_TITLES[route]}
          status={status}
          notificationCount={notifications.length}
          onEmergencyStop={handleEmergencyStop}
          onOpenNotifications={() => setDrawerOpen(true)}
        />

        <main className="flex-1 overflow-y-auto p-6 space-y-5">
          {error && <ErrorBanner message={error} onRetry={refresh} />}
          {error && error.includes('401') && (
            <form
              onSubmit={(e) => {
                e.preventDefault();
                setLaunchToken(devTokenInput);
                setDevTokenInput('');
                void refresh();
              }}
              className="flex items-center gap-2 border border-[var(--border-subtle)] bg-black/50 p-3 text-xs"
            >
              <span className="text-[var(--text-secondary)]">Vite Dev Token:</span>
              <input
                type="password"
                placeholder="Paste per-launch token..."
                value={devTokenInput}
                onChange={(e) => setDevTokenInput(e.target.value)}
                className="flex-1 border border-[var(--border-subtle)] bg-black px-2.5 py-1 text-[var(--text-primary)]"
              />
              <button
                type="submit"
                className="border border-[var(--border-subtle)] bg-white/10 px-3 py-1 text-[var(--text-primary)] hover:bg-white/20"
              >
                Authenticate
              </button>
            </form>
          )}

          {loading ? (
            <LoadingState />
          ) : route === 'overview' && status ? (
            <OverviewDashboard
              status={status}
              notifications={notifications}
              onSwitchMode={handleSwitchMode}
              onClearNotifications={handleClearNotifications}
              onNavigate={setRoute}
            />
          ) : route === 'holo-desk' && status ? (
            <HoloDeskView
              status={status}
              onRefreshSystem={refresh}
              onEmergencyStop={handleEmergencyStop}
            />
          ) : route === 'live' && status ? (
            <LiveRecognitionView status={status} onRefresh={refresh} />
          ) : route === 'studio' && status ? (
            <CustomGestureStudioView status={status} onRefreshSystem={refresh} />
          ) : route === 'models' ? (
            <ModelsTrainingView onRefreshSystem={refresh} />
          ) : route === 'isl' && status ? (
            <ISLWorkspaceView status={status} onRefreshSystem={refresh} />
          ) : route === 'gesture-os' ? (
            <GestureOSView onRefreshSystem={refresh} />
          ) : route === 'intelligence' ? (
            <IntelligenceView onRefreshSystem={refresh} />
          ) : route === 'analytics' ? (
            <AnalyticsView />
          ) : route === 'profiles' ? (
            <ProfilesView onRefreshSystem={refresh} />
          ) : (
            <SettingsView onRefreshSystem={refresh} />
          )}
        </main>
      </div>

      <NotificationsDrawer
        open={drawerOpen}
        items={notifications}
        onClose={() => setDrawerOpen(false)}
        onClear={handleClearNotifications}
      />
      </div>
    </div>
  );
}

export default App;
