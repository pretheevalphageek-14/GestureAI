import React from 'react';
import { Palette, RotateCcw, Sparkles } from 'lucide-react';
import { useTheme } from '../../themes/ThemeContext';
import { THEME_LIST } from '../../themes/themeRegistry';
import { Badge, Button, Card } from '../ui/Primitives';

const ACCENT_PRESETS = ['#38bdf8', '#7dd3fc', '#a3e635', '#34d399', '#e4e4e7', '#f472b6'];

export const ThemeCustomizerCard: React.FC = () => {
  const {
    themeId,
    customAccent,
    reducedMotion,
    staticBackdrop,
    setThemeId,
    setCustomAccent,
    setReducedMotion,
    setStaticBackdrop,
    resetTheme,
  } = useTheme();

  return (
    <Card>
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2">
          <Palette className="h-4 w-4 text-[var(--accent-primary)]" />
          <div>
            <h3 className="text-sm font-semibold text-[var(--text-primary)]">
              Cinematic Multi-Theme System
            </h3>
            <p className="text-xs text-[var(--text-secondary)]">
              Live theme switching across SnowLine, Mazea, Pinea, and Obsidian
            </p>
          </div>
        </div>
        <Button variant="secondary" onClick={resetTheme} className="text-xs">
          <RotateCcw className="h-3.5 w-3.5" /> Reset Theme
        </Button>
      </div>

      <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
        {THEME_LIST.map((t) => {
          const active = t.id === themeId;
          return (
            <button
              key={t.id}
              type="button"
              onClick={() => setThemeId(t.id)}
              className={`group rounded-xl border p-3 text-left transition-all ${
                active
                  ? 'border-[var(--accent-primary)] bg-white/5 ring-1 ring-[var(--accent-primary)]'
                  : 'border-[var(--border-subtle)] bg-black/20 hover:border-white/25'
              }`}
            >
              <div
                className="h-14 w-full rounded-lg border border-white/10"
                style={{ background: t.previewGradient }}
              />
              <div className="mt-2.5 flex items-center justify-between">
                <span className="text-xs font-semibold text-[var(--text-primary)]">{t.name}</span>
                {active && <Badge tone="info">ACTIVE</Badge>}
              </div>
              <p className="text-[11px] font-medium text-[var(--accent-primary)]">{t.subtitle}</p>
              <p className="mt-1 text-[11px] text-[var(--text-secondary)] line-clamp-2">
                {t.description}
              </p>
            </button>
          );
        })}
      </div>

      <div className="mt-4 flex flex-wrap items-center justify-between gap-4 border-t border-[var(--border-subtle)] pt-4 text-xs">
        <div className="flex items-center gap-2">
          <Sparkles className="h-3.5 w-3.5 text-[var(--accent-primary)]" />
          <span className="text-[var(--text-secondary)]">Accent Override:</span>
          {ACCENT_PRESETS.map((hex) => (
            <button
              key={hex}
              type="button"
              aria-label={`Accent ${hex}`}
              onClick={() => setCustomAccent(hex)}
              className={`h-5 w-5 rounded-full border transition-transform ${
                customAccent === hex ? 'scale-110 border-white' : 'border-white/20'
              }`}
              style={{ background: hex }}
            />
          ))}
          {customAccent && (
            <button
              type="button"
              onClick={() => setCustomAccent(null)}
              className="ml-1 text-[11px] text-[var(--text-secondary)] underline"
            >
              Default
            </button>
          )}
        </div>

        <div className="flex flex-wrap items-center gap-4 text-[var(--text-secondary)]">
          <label className="flex items-center gap-2">
            <input
              type="checkbox"
              checked={reducedMotion}
              onChange={(e) => setReducedMotion(e.target.checked)}
            />
            Reduced Motion
          </label>
          <label className="flex items-center gap-2">
            <input
              type="checkbox"
              checked={staticBackdrop}
              onChange={(e) => setStaticBackdrop(e.target.checked)}
            />
            Static Fallback Background
          </label>
        </div>
      </div>
    </Card>
  );
};
