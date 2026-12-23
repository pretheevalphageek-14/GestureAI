import React from 'react';
import { useTheme } from '../../themes/ThemeContext';

export const DynamicBackdrop: React.FC = () => {
  const { theme, reducedMotion, staticBackdrop } = useTheme();

  if (staticBackdrop || theme.atmosphere === 'blackops') {
    return (
      <div
        aria-hidden="true"
        className="pointer-events-none fixed inset-0 z-0 transition-colors duration-500"
        style={{
          background: theme.tokens.bgCanvas,
          backgroundImage:
            theme.atmosphere === 'blackops' && !staticBackdrop
              ? 'linear-gradient(rgba(255,255,255,0.03) 1px, transparent 1px), linear-gradient(90deg, rgba(255,255,255,0.03) 1px, transparent 1px)'
              : undefined,
          backgroundSize: theme.atmosphere === 'blackops' ? '40px 40px' : undefined,
        }}
      />
    );
  }

  return (
    <div
      aria-hidden="true"
      className="pointer-events-none fixed inset-0 z-0 overflow-hidden transition-colors duration-500"
      style={{ background: theme.tokens.bgCanvas }}
    >
      {/* Ambient Radial Illumination */}
      <div
        className={`absolute -top-40 left-1/4 h-[520px] w-[520px] rounded-full blur-3xl opacity-25 transition-all duration-700 ${
          reducedMotion ? '' : 'animate-pulse'
        }`}
        style={{ background: theme.tokens.accentPrimary }}
      />
      <div
        className="absolute -bottom-48 right-1/5 h-[460px] w-[460px] rounded-full blur-3xl opacity-15 transition-all duration-700"
        style={{ background: theme.tokens.accentSecondary }}
      />

      {/* Theme-Specific Original Vector Atmosphere */}
      {theme.atmosphere === 'arctic' && (
        <svg
          viewBox="0 0 1440 500"
          preserveAspectRatio="none"
          className="absolute bottom-0 left-0 h-72 w-full opacity-25"
        >
          <path
            d="M0,420 L180,260 L340,340 L560,150 L790,310 L980,180 L1220,300 L1440,210 L1440,500 L0,500 Z"
            fill="url(#snowGrad1)"
          />
          <path
            d="M0,460 L260,330 L480,410 L720,250 L960,380 L1180,270 L1440,360 L1440,500 L0,500 Z"
            fill="url(#snowGrad2)"
          />
          <defs>
            <linearGradient id="snowGrad1" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#7dd3fc" stopOpacity="0.45" />
              <stop offset="100%" stopColor="#07111d" stopOpacity="0.05" />
            </linearGradient>
            <linearGradient id="snowGrad2" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#bae6fd" stopOpacity="0.28" />
              <stop offset="100%" stopColor="#07111d" stopOpacity="0.0" />
            </linearGradient>
          </defs>
        </svg>
      )}

      {theme.atmosphere === 'forest' && (
        <svg
          viewBox="0 0 1440 600"
          preserveAspectRatio="none"
          className="absolute inset-0 h-full w-full opacity-15"
        >
          <g stroke="#a3e635" strokeWidth="1.2" fill="none">
            <path d="M120,120 H540 V240 H320 V380 H760 V180 H1120 V440 H860" />
            <path d="M240,520 V300 H440 V460 H660 V280 H940 V520 H1300" />
            <path d="M40,220 H200 V80 H820 V140 H1340 V320 H1180" />
          </g>
        </svg>
      )}

      {theme.atmosphere === 'monochrome' && (
        <svg
          viewBox="0 0 1440 400"
          preserveAspectRatio="none"
          className="absolute bottom-0 left-0 h-64 w-full opacity-20"
        >
          <path
            d="M0,400 L90,260 L150,320 L230,210 L310,330 L420,230 L510,310 L640,190 L740,320 L860,220 L980,310 L1100,200 L1240,320 L1360,240 L1440,310 L1440,400 Z"
            fill="#d4d4d8"
            fillOpacity="0.18"
          />
        </svg>
      )}
    </div>
  );
};
