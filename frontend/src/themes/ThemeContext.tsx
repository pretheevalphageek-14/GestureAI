import React, { createContext, useContext, useEffect, useState } from 'react';
import { THEME_REGISTRY, type ThemeDefinition, type ThemeId } from './themeRegistry';

interface ThemeContextValue {
  themeId: ThemeId;
  theme: ThemeDefinition;
  customAccent: string | null;
  reducedMotion: boolean;
  staticBackdrop: boolean;
  setThemeId: (id: ThemeId) => void;
  setCustomAccent: (hex: string | null) => void;
  setReducedMotion: (v: boolean) => void;
  setStaticBackdrop: (v: boolean) => void;
  resetTheme: () => void;
}

const STORAGE_KEY = 'gestureai_theme_prefs_v1';

const ThemeContext = createContext<ThemeContextValue | null>(null);

export const ThemeProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [themeId, setThemeId] = useState<ThemeId>(() => {
    try {
      const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) || '{}');
      if (saved.themeId && saved.themeId in THEME_REGISTRY) return saved.themeId as ThemeId;
    } catch {
      // ignore storage errors
    }
    return 'blackops';
  });

  const [customAccent, setCustomAccent] = useState<string | null>(() => {
    try {
      const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) || '{}');
      return typeof saved.customAccent === 'string' ? saved.customAccent : null;
    } catch {
      return null;
    }
  });

  const [reducedMotion, setReducedMotion] = useState<boolean>(() => {
    try {
      const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) || '{}');
      return Boolean(saved.reducedMotion);
    } catch {
      return false;
    }
  });

  const [staticBackdrop, setStaticBackdrop] = useState<boolean>(() => {
    try {
      const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) || '{}');
      return Boolean(saved.staticBackdrop);
    } catch {
      return false;
    }
  });

  const theme = THEME_REGISTRY[themeId] ?? THEME_REGISTRY.snowline;

  useEffect(() => {
    const root = document.documentElement.style;
    document.documentElement.setAttribute('data-theme', themeId);
    const t = theme.tokens;
    const accent = customAccent || t.accentPrimary;

    root.setProperty('--bg-canvas', t.bgCanvas);
    root.setProperty('--bg-surface', t.bgSurface);
    root.setProperty('--bg-glass', t.bgGlass);
    root.setProperty('--bg-sidebar', t.bgSidebar);
    root.setProperty('--bg-header', t.bgHeader);
    root.setProperty('--border-subtle', t.borderSubtle);
    root.setProperty('--text-primary', t.textPrimary);
    root.setProperty('--text-secondary', t.textSecondary);
    root.setProperty('--accent-primary', accent);
    root.setProperty('--accent-secondary', t.accentSecondary);
    root.setProperty('--chart-primary', accent);
    root.setProperty('--chart-secondary', t.chartSecondary);
    root.setProperty('--chart-tertiary', t.chartTertiary);

    try {
      localStorage.setItem(
        STORAGE_KEY,
        JSON.stringify({ themeId, customAccent, reducedMotion, staticBackdrop })
      );
    } catch {
      // ignore
    }
  }, [theme, themeId, customAccent, reducedMotion, staticBackdrop]);

  const resetTheme = () => {
    setThemeId('blackops');
    setCustomAccent(null);
    setReducedMotion(false);
    setStaticBackdrop(false);
  };

  return (
    <ThemeContext.Provider
      value={{
        themeId,
        theme,
        customAccent,
        reducedMotion,
        staticBackdrop,
        setThemeId,
        setCustomAccent,
        setReducedMotion,
        setStaticBackdrop,
        resetTheme,
      }}
    >
      {children}
    </ThemeContext.Provider>
  );
};

export function useTheme(): ThemeContextValue {
  const ctx = useContext(ThemeContext);
  if (!ctx) throw new Error('useTheme must be used within ThemeProvider');
  return ctx;
}
