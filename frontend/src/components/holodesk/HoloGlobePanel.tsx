import React, { Suspense, lazy, useEffect, useMemo, useState } from 'react';
import { Globe2 } from 'lucide-react';
import type { CityCameraFeed } from './HoloCameraPanel';

const Globe = lazy(() => import('react-globe.gl'));

interface HoloGlobePanelProps {
  cameras: CityCameraFeed[];
  onSelectCity: (city: string) => void;
}

function hasWebGL(): boolean {
  try {
    const canvas = document.createElement('canvas');
    return Boolean(canvas.getContext('webgl') || canvas.getContext('experimental-webgl'));
  } catch {
    return false;
  }
}

export const HoloGlobePanel: React.FC<HoloGlobePanelProps> = ({ cameras, onSelectCity }) => {
  const [webglSupported, setWebglSupported] = useState(true);

  useEffect(() => {
    setWebglSupported(hasWebGL());
  }, []);

  const pointsData = useMemo(
    () =>
      cameras
        .filter((c) => typeof c.metadata?.lat === 'number' && typeof c.metadata?.lng === 'number')
        .map((c) => ({
          city: c.city,
          name: c.display_name,
          lat: c.metadata!.lat!,
          lng: c.metadata!.lng!,
          size: 0.55,
          color: '#22d3ee',
        })),
    [cameras]
  );

  const arcsData = useMemo(() => {
    if (pointsData.length < 2) return [];
    const arcs = [];
    for (let i = 0; i < pointsData.length; i += 1) {
      const a = pointsData[i];
      const b = pointsData[(i + 1) % pointsData.length];
      arcs.push({
        startLat: a.lat,
        startLng: a.lng,
        endLat: b.lat,
        endLng: b.lng,
        color: ['#22d3ee', '#38bdf8'],
      });
    }
    return arcs;
  }, [pointsData]);

  if (!webglSupported) {
    return (
      <div className="flex h-full flex-col items-center justify-center gap-2 text-center font-mono text-xs text-cyan-200">
        <Globe2 className="h-8 w-8 text-cyan-400" />
        <p>WebGL unavailable. Select a city directly:</p>
        <div className="flex gap-2">
          {cameras.map((c) => (
            <button
              key={c.city}
              type="button"
              onClick={() => onSelectCity(c.city)}
              className="rounded border border-cyan-400/40 bg-cyan-500/15 px-2.5 py-1 text-[11px] hover:bg-cyan-500/30"
            >
              {c.display_name}
            </button>
          ))}
        </div>
      </div>
    );
  }

  return (
    <div className="relative flex h-full w-full items-center justify-center overflow-hidden rounded border border-cyan-500/20 bg-black/50">
      <Suspense
        fallback={
          <div className="font-mono text-xs text-cyan-300">Loading 3D Holographic Globe...</div>
        }
      >
        <Globe
          width={360}
          height={250}
          backgroundColor="rgba(0,0,0,0)"
          showAtmosphere
          atmosphereColor="#22d3ee"
          atmosphereAltitude={0.18}
          pointsData={pointsData}
          pointLat="lat"
          pointLng="lng"
          pointColor="color"
          pointAltitude={0.08}
          pointRadius="size"
          pointLabel="name"
          onPointClick={(pt: object) => {
            const item = pt as { city?: string };
            if (item.city) onSelectCity(item.city);
          }}
          arcsData={arcsData}
          arcColor="color"
          arcDashLength={0.4}
          arcDashGap={0.2}
          arcDashAnimateTime={2200}
        />
      </Suspense>
      <div className="absolute bottom-2 left-2 right-2 flex justify-center gap-1.5">
        {cameras.map((c) => (
          <button
            key={c.city}
            type="button"
            onClick={() => onSelectCity(c.city)}
            className="rounded border border-cyan-400/40 bg-slate-950/80 px-2 py-0.5 font-mono text-[10px] text-cyan-200 hover:bg-cyan-500/25"
          >
            {c.display_name}
          </button>
        ))}
      </div>
    </div>
  );
};
