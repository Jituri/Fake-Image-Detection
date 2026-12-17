import { useState } from 'react';

export default function VideoFrameChart({ frames, threshold }) {
  const [hovered, setHovered] = useState(null);
  if (!frames || frames.length === 0) return null;

  const W = 680;
  const H = 220;
  const padL = 44;
  const padR = 16;
  const padT = 18;
  const padB = 34;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const thrY = padT + (1 - threshold) * plotH;
  const barGap = 8;
  const barW = Math.max(10, Math.min(40, (plotW - barGap * frames.length) / frames.length));
  const step = plotW / frames.length;

  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <div>
          <h3 className="text-sm font-semibold text-white">Per-Frame Manipulation Score</h3>
          <p className="text-xs text-slate-400">
            Dashed line shows the model threshold ({Math.round(threshold * 100)}%). Hover any bar for frame details.
          </p>
        </div>
        {hovered && (
          <div className="rounded-lg border border-slate-700 bg-slate-950 px-3 py-1 text-xs text-slate-200">
            Frame #{hovered.frame_index} ({hovered.timestamp_sec}s) —{' '}
            {hovered.face_detected && hovered.score !== null
              ? `${(hovered.score * 100).toFixed(1)}% (${hovered.label})`
              : 'No face detected'}
          </div>
        )}
      </div>

      <div className="w-full overflow-x-auto">
        <svg viewBox={`0 0 ${W} ${H}`} className="min-w-[460px] w-full">
          {[0, 0.25, 0.5, 0.75, 1].map((tick) => {
            const y = padT + (1 - tick) * plotH;
            return (
              <g key={tick}>
                <line x1={padL} y1={y} x2={W - padR} y2={y} stroke="#1e293b" strokeWidth="1" />
                <text x={padL - 8} y={y + 4} textAnchor="end" fill="#94a3b8" fontSize="11">
                  {Math.round(tick * 100)}%
                </text>
              </g>
            );
          })}

          <line
            x1={padL}
            y1={thrY}
            x2={W - padR}
            y2={thrY}
            stroke="#f59e0b"
            strokeDasharray="5 4"
            strokeWidth="1.5"
          />

          {frames.map((f, i) => {
            const cx = padL + i * step + step / 2;
            const x = cx - barW / 2;
            const score = f.face_detected && f.score !== null ? f.score : 0;
            const barH = Math.max(4, score * plotH);
            const y = padT + plotH - barH;
            let fill = '#475569';
            if (f.face_detected) {
              if (f.label === 'Potentially Manipulated') fill = '#f43f5e';
              else if (f.label === 'Uncertain') fill = '#f59e0b';
              else fill = '#10b981';
            }

            return (
              <g
                key={f.frame_index}
                onMouseEnter={() => setHovered(f)}
                onMouseLeave={() => setHovered(null)}
                className="cursor-pointer"
              >
                <rect x={x} y={y} width={barW} height={barH} rx="4" fill={fill} opacity="0.9" />
                <text x={cx} y={H - 12} textAnchor="middle" fill="#94a3b8" fontSize="11">
                  {f.timestamp_sec}s
                </text>
              </g>
            );
          })}
        </svg>
      </div>
    </div>
  );
}

