import React, { useEffect, useState } from 'react';
import { Activity, Cpu, HardDrive } from 'lucide-react';
import { apiClient } from '../../api/client';

interface MonitorData {
  cpu_percent: number;
  ram_percent: number;
  ram_used_gb: number;
  ram_total_gb: number;
  process_memory_mb: number;
  gpu: {
    available: boolean;
    name: string | null;
    utilization_pct: number | null;
    memory_used_mb: number | null;
    memory_total_mb: number | null;
    temperature_c: number | null;
    reason: string | null;
  };
  high_alert_active: boolean;
  camera_status: string;
  tracking_status: string;
  voice_status: string;
}

export const HoloMonitorPanel: React.FC<{ wsStatus: string }> = ({ wsStatus }) => {
  const [data, setData] = useState<MonitorData | null>(null);

  useEffect(() => {
    const load = () => {
      void apiClient
        .getHoloSystemMonitor()
        .then(setData)
        .catch(() => undefined);
    };
    load();
    const t = window.setInterval(load, 1500);
    return () => window.clearInterval(t);
  }, []);

  if (!data) {
    return <div className="font-mono text-[11px] text-cyan-300/70">Sampling system metrics...</div>;
  }

  return (
    <div className="space-y-2.5 font-mono text-[11px]">
      <div>
        <div className="flex justify-between text-cyan-200">
          <span className="flex items-center gap-1"><Cpu className="h-3 w-3" /> CPU</span>
          <span>{data.cpu_percent.toFixed(1)}%</span>
        </div>
        <div className="mt-1 h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
          <div
            style={{ width: `${Math.min(100, data.cpu_percent)}%` }}
            className={`h-full transition-all ${data.cpu_percent >= 85 ? 'bg-rose-400' : 'bg-cyan-400'}`}
          />
        </div>
      </div>

      <div>
        <div className="flex justify-between text-cyan-200">
          <span className="flex items-center gap-1"><HardDrive className="h-3 w-3" /> RAM</span>
          <span>{data.ram_percent.toFixed(1)}% ({data.ram_used_gb}/{data.ram_total_gb} GB)</span>
        </div>
        <div className="mt-1 h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
          <div
            style={{ width: `${Math.min(100, data.ram_percent)}%` }}
            className={`h-full transition-all ${data.ram_percent >= 85 ? 'bg-rose-400' : 'bg-sky-400'}`}
          />
        </div>
      </div>

      <div className="rounded border border-cyan-500/20 bg-slate-900/70 p-2 text-[10px]">
        {data.gpu.available ? (
          <div className="space-y-1">
            <div className="text-cyan-100">{data.gpu.name}</div>
            <div className="flex justify-between text-cyan-300/80">
              <span>GPU: {data.gpu.utilization_pct}%</span>
              <span>VRAM: {data.gpu.memory_used_mb}/{data.gpu.memory_total_mb} MB</span>
              {data.gpu.temperature_c !== null && <span>{data.gpu.temperature_c}°C</span>}
            </div>
          </div>
        ) : (
          <div className="text-cyan-300/70">GPU: N/A ({data.gpu.reason || 'unsupported'})</div>
        )}
      </div>

      <div className="grid grid-cols-2 gap-1.5 border-t border-cyan-500/20 pt-2 text-[10px]">
        <span className="flex items-center gap-1 text-cyan-200">
          <Activity className="h-3 w-3 text-cyan-400" /> CAM: {data.camera_status}
        </span>
        <span className="text-cyan-200">TRACK: {data.tracking_status}</span>
        <span className="text-cyan-200">VOICE: {data.voice_status}</span>
        <span className="text-cyan-200">WS: {wsStatus.toUpperCase()}</span>
      </div>
    </div>
  );
};
