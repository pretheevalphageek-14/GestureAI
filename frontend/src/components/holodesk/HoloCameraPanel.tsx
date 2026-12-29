import React, { useState } from 'react';
import { AlertTriangle, Radio } from 'lucide-react';

export interface CityCameraFeed {
  city: string;
  display_name: string;
  stream_url: string;
  provider: string;
  embed_url: string;
  enabled: boolean;
  metadata?: { lat?: number; lng?: number; country?: string; note?: string };
}

interface HoloCameraPanelProps {
  camera: CityCameraFeed | null;
  city: string;
  onSaveEmbedUrl: (city: string, embedUrl: string) => Promise<void>;
}

function isEmbeddableHttpUrl(url: string): boolean {
  try {
    const parsed = new URL(url);
    return parsed.protocol === 'https:' || parsed.protocol === 'http:';
  } catch {
    return false;
  }
}

export const HoloCameraPanel: React.FC<HoloCameraPanelProps> = ({
  camera,
  city,
  onSaveEmbedUrl,
}) => {
  const [urlInput, setUrlInput] = useState(camera?.embed_url ?? '');
  const [streamError, setStreamError] = useState(false);

  const embedUrl = camera?.embed_url?.trim() ?? '';
  const hasValidEmbed = Boolean(camera?.enabled && embedUrl && isEmbeddableHttpUrl(embedUrl) && !streamError);

  return (
    <div className="flex h-full flex-col gap-2">
      <div className="flex items-center justify-between font-mono text-[10px]">
        <span className="flex items-center gap-1.5 text-cyan-200">
          <Radio className={`h-3 w-3 ${hasValidEmbed ? 'text-emerald-400' : 'text-amber-400'}`} />
          {camera?.display_name || city.toUpperCase()} ({camera?.metadata?.country ?? 'LIVE'})
        </span>
        <span className="rounded border border-cyan-500/30 px-1.5 py-0.5 text-[9px] text-cyan-300">
          {!camera?.enabled ? 'DISABLED' : hasValidEmbed ? 'STREAM READY' : streamError ? 'OFFLINE / BLOCKED' : 'UNCONFIGURED'}
        </span>
      </div>

      {hasValidEmbed ? (
        <iframe
          title={`${camera?.display_name || city} Live Stream`}
          src={embedUrl}
          onError={() => setStreamError(true)}
          allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture"
          allowFullScreen
          className="h-full min-h-[140px] w-full flex-1 rounded border border-cyan-500/30 bg-black"
        />
      ) : (
        <div className="flex flex-1 flex-col items-center justify-center rounded border border-amber-500/30 bg-slate-900/80 p-3 text-center">
          <AlertTriangle className="mb-1.5 h-5 w-5 text-amber-400" />
          <p className="font-mono text-[11px] text-amber-100">
            {streamError
              ? 'Stream failed to load or embedding was blocked.'
              : 'No public embed URL configured in config/cameras.json.'}
          </p>
          <p className="mt-1 text-[10px] text-cyan-200/70">
            Paste a public YouTube embed URL (https://www.youtube.com/embed/...) to activate.
          </p>
          <form
            onSubmit={(e) => {
              e.preventDefault();
              setStreamError(false);
              void onSaveEmbedUrl(city, urlInput);
            }}
            className="mt-2 flex w-full gap-1.5"
          >
            <input
              type="url"
              placeholder="https://www.youtube.com/embed/..."
              value={urlInput}
              onChange={(e) => setUrlInput(e.target.value)}
              className="flex-1 rounded border border-cyan-500/30 bg-black/70 px-2 py-1 text-[10px] text-cyan-100"
            />
            <button
              type="submit"
              className="rounded border border-cyan-400/50 bg-cyan-500/20 px-2 py-1 font-mono text-[10px] text-cyan-100 hover:bg-cyan-500/35"
            >
              Set
            </button>
          </form>
        </div>
      )}
    </div>
  );
};
