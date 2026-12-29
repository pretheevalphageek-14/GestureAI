import React from 'react';
import { Maximize2, Minimize2, RotateCcw, X } from 'lucide-react';
import type { HoloWindowState } from './windowManager';

interface HoloWindowProps {
  win: HoloWindowState;
  isSelected: boolean;
  onSelect: (id: string) => void;
  onClose: (id: string) => void;
  onMinimize: (id: string) => void;
  onToggleMaximize: (id: string) => void;
  children: React.ReactNode;
}

export const HoloWindow: React.FC<HoloWindowProps> = ({
  win,
  isSelected,
  onSelect,
  onClose,
  onMinimize,
  onToggleMaximize,
  children,
}) => {
  if (win.minimized) return null;

  return (
    <section
      onMouseDown={() => onSelect(win.id)}
      style={{
        left: `${win.x}px`,
        top: `${win.y}px`,
        width: `${win.width}px`,
        height: `${win.height}px`,
        zIndex: 10 + win.zIndex,
      }}
      className={`absolute flex flex-col overflow-hidden rounded-xl border bg-slate-950/75 backdrop-blur-xl transition-shadow duration-200 ${
        isSelected
          ? 'border-cyan-400/75 shadow-[0_0_28px_rgba(34,211,238,0.28)]'
          : 'border-cyan-500/30 shadow-[0_0_16px_rgba(14,165,233,0.12)]'
      }`}
    >
      <header className="flex items-center justify-between border-b border-cyan-500/25 bg-cyan-950/35 px-3 py-2">
        <div className="flex items-center gap-2">
          <span
            className={`h-2 w-2 rounded-full ${
              isSelected ? 'bg-cyan-300 shadow-[0_0_8px_#67e8f9]' : 'bg-sky-500/60'
            }`}
          />
          <h3 className="font-mono text-[11px] font-semibold uppercase tracking-[0.18em] text-cyan-100">
            {win.title}
          </h3>
        </div>
        <div className="flex items-center gap-1">
          <button
            type="button"
            aria-label={`Minimize ${win.title}`}
            onClick={(e) => {
              e.stopPropagation();
              onMinimize(win.id);
            }}
            className="rounded p-1 text-cyan-300/80 hover:bg-cyan-500/20 hover:text-cyan-100"
          >
            <Minimize2 className="h-3 w-3" />
          </button>
          <button
            type="button"
            aria-label={win.maximized ? `Restore ${win.title}` : `Maximize ${win.title}`}
            onClick={(e) => {
              e.stopPropagation();
              onToggleMaximize(win.id);
            }}
            className="rounded p-1 text-cyan-300/80 hover:bg-cyan-500/20 hover:text-cyan-100"
          >
            {win.maximized ? <RotateCcw className="h-3 w-3" /> : <Maximize2 className="h-3 w-3" />}
          </button>
          <button
            type="button"
            aria-label={`Close ${win.title}`}
            onClick={(e) => {
              e.stopPropagation();
              onClose(win.id);
            }}
            className="rounded p-1 text-rose-300/80 hover:bg-rose-500/25 hover:text-rose-100"
          >
            <X className="h-3 w-3" />
          </button>
        </div>
      </header>
      <div className="flex-1 overflow-auto p-3 text-xs text-cyan-50/90">{children}</div>
    </section>
  );
};
