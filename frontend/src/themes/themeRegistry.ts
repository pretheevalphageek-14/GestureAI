export type ThemeId = 'blackops' | 'obsidian' | 'snowline' | 'mazea' | 'pinea';

export interface ThemeTokens {
  bgCanvas: string;
  bgSurface: string;
  bgGlass: string;
  bgSidebar: string;
  bgHeader: string;
  borderSubtle: string;
  textPrimary: string;
  textSecondary: string;
  accentPrimary: string;
  accentSecondary: string;
  chartPrimary: string;
  chartSecondary: string;
  chartTertiary: string;
}

export interface ThemeDefinition {
  id: ThemeId;
  name: string;
  subtitle: string;
  description: string;
  atmosphere: 'blackops' | 'arctic' | 'forest' | 'monochrome' | 'obsidian';
  previewGradient: string;
  tokens: ThemeTokens;
}

export const THEME_REGISTRY: Record<ThemeId, ThemeDefinition> = {
  blackops: {
    id: 'blackops',
    name: 'Black Ops',
    subtitle: 'Monochrome Intelligence',
    description:
      'Pure black, dark graphite panels, crisp white/grey borders, and high-density technical telemetry.',
    atmosphere: 'blackops',
    previewGradient: 'linear-gradient(135deg, #000000 0%, #121212 65%, #ffffff 155%)',
    tokens: {
      bgCanvas: '#000000',
      bgSurface: '#0b0b0b',
      bgGlass: 'rgba(13, 13, 13, 0.92)',
      bgSidebar: 'rgba(6, 6, 6, 0.96)',
      bgHeader: 'rgba(8, 8, 8, 0.94)',
      borderSubtle: 'rgba(255, 255, 255, 0.16)',
      textPrimary: '#ffffff',
      textSecondary: '#8e8e93',
      accentPrimary: '#ffffff',
      accentSecondary: '#a3a3a3',
      chartPrimary: '#ffffff',
      chartSecondary: '#a3a3a3',
      chartTertiary: '#52525b',
    },
  },
  obsidian: {
    id: 'obsidian',
    name: 'Obsidian Core',
    subtitle: 'Default Dark AI',
    description: 'Clean dark-first studio slate with crisp sky-blue telemetry accents.',
    atmosphere: 'obsidian',
    previewGradient: 'linear-gradient(135deg, #090b10 0%, #111622 60%, #0ea5e9 140%)',
    tokens: {
      bgCanvas: '#090b10',
      bgSurface: '#111622',
      bgGlass: 'rgba(17, 22, 34, 0.78)',
      bgSidebar: 'rgba(11, 14, 21, 0.90)',
      bgHeader: 'rgba(13, 17, 26, 0.85)',
      borderSubtle: 'rgba(148, 163, 184, 0.14)',
      textPrimary: '#f1f5f9',
      textSecondary: '#94a3b8',
      accentPrimary: '#38bdf8',
      accentSecondary: '#818cf8',
      chartPrimary: '#38bdf8',
      chartSecondary: '#818cf8',
      chartTertiary: '#34d399',
    },
  },
  snowline: {
    id: 'snowline',
    name: 'SnowLine',
    subtitle: 'Arctic Intelligence',
    description:
      'Icy blue & slate frosted glass inspired by high-altitude winter rail operations.',
    atmosphere: 'arctic',
    previewGradient: 'linear-gradient(135deg, #07111e 0%, #152538 55%, #7dd3fc 130%)',
    tokens: {
      bgCanvas: '#07111d',
      bgSurface: '#0f1d2e',
      bgGlass: 'rgba(15, 29, 46, 0.72)',
      bgSidebar: 'rgba(8, 18, 30, 0.86)',
      bgHeader: 'rgba(10, 22, 37, 0.82)',
      borderSubtle: 'rgba(125, 211, 252, 0.18)',
      textPrimary: '#f0f9ff',
      textSecondary: '#93b4d0',
      accentPrimary: '#7dd3fc',
      accentSecondary: '#38bdf8',
      chartPrimary: '#7dd3fc',
      chartSecondary: '#60a5fa',
      chartTertiary: '#a5f3fc',
    },
  },
  mazea: {
    id: 'mazea',
    name: 'Mazea',
    subtitle: 'Organic Intelligence',
    description:
      'Deep forest green, moss, and subtle lime highlights with geometric hedge-maze depth.',
    atmosphere: 'forest',
    previewGradient: 'linear-gradient(135deg, #06120b 0%, #102619 55%, #a3e635 140%)',
    tokens: {
      bgCanvas: '#06120b',
      bgSurface: '#0d1f15',
      bgGlass: 'rgba(13, 31, 21, 0.76)',
      bgSidebar: 'rgba(7, 19, 12, 0.88)',
      bgHeader: 'rgba(9, 24, 16, 0.84)',
      borderSubtle: 'rgba(163, 230, 53, 0.16)',
      textPrimary: '#ecfdf5',
      textSecondary: '#86a793',
      accentPrimary: '#a3e635',
      accentSecondary: '#34d399',
      chartPrimary: '#a3e635',
      chartSecondary: '#34d399',
      chartTertiary: '#bef264',
    },
  },
  pinea: {
    id: 'pinea',
    name: 'Pinea',
    subtitle: 'Nature Intelligence',
    description:
      'Calm, editorial monochromatic charcoal & silver over misted monochrome pine silhouettes.',
    atmosphere: 'monochrome',
    previewGradient: 'linear-gradient(135deg, #070809 0%, #181a1f 60%, #e4e4e7 145%)',
    tokens: {
      bgCanvas: '#07080a',
      bgSurface: '#121418',
      bgGlass: 'rgba(18, 20, 24, 0.78)',
      bgSidebar: 'rgba(10, 11, 14, 0.90)',
      bgHeader: 'rgba(13, 15, 18, 0.86)',
      borderSubtle: 'rgba(228, 228, 231, 0.14)',
      textPrimary: '#fafafa',
      textSecondary: '#a1a1aa',
      accentPrimary: '#e4e4e7',
      accentSecondary: '#a1a1aa',
      chartPrimary: '#f4f4f5',
      chartSecondary: '#a1a1aa',
      chartTertiary: '#71717a',
    },
  },
};

export const THEME_LIST: ThemeDefinition[] = Object.values(THEME_REGISTRY);
