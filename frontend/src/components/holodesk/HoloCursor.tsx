import React from 'react';
import type { CursorPoint } from './types';

interface HoloCursorProps {
  point: CursorPoint | null;
  pinch: boolean;
  label: string;
  accent?: 'cyan' | 'blue';
}

export const HoloCursor: React.FC<HoloCursorProps> = ({
  point,
  pinch,
  label,
  accent = 'cyan',
}) => {
  if (!point) return null;

  const ringColor = accent === 'cyan' ? 'border-cyan-300 shadow-cyan-400/60' : 'border-sky-300 shadow-sky-400/60';
  const dotColor = pinch ? 'bg-amber-300 scale-125' : accent === 'cyan' ? 'bg-cyan-300' : 'bg-sky-300';

  return (
    <div
      style={{
        transform: `translate3d(${point.x}px, ${point.y}px, 0)`,
      }}
      className="pointer-events-none absolute left-0 top-0 z-50 -translate-x-1/2 -translate-y-1/2 transition-transform duration-75 ease-out"
    >
      <div
        className={`relative flex h-9 w-9 items-center justify-center rounded-full border ${ringColor} bg-cyan-950/20 shadow-[0_0_18px_rgba(34,211,238,0.45)] backdrop-blur-sm transition-transform duration-150 ${
          pinch ? 'scale-75 border-amber-300' : 'scale-100'
        }`}
      >
        <div className={`h-2.5 w-2.5 rounded-full transition-all ${dotColor}`} />
      </div>
      <span className="mt-1 block text-center font-mono text-[9px] uppercase tracking-widest text-cyan-200/90 drop-shadow">
        {label} {pinch ? '· PINCH' : ''}
      </span>
    </div>
  );
};
