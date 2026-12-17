const SERIES_COLORS = {
  custom_cnn: '#38bdf8',
  xception: '#f59e0b',
  vit: '#10b981',
  xception_freq: '#f43f5e',
  clip_multigen: '#a855f7',
};

export default function RocChart({ models, split }) {
  if (!models) return null;
  const W = 440;
  const H = 310;
  const padL = 46;
  const padR = 16;
  const padT = 16;
  const padB = 38;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const entries = Object.entries(models);

  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
      <div className="mb-2 flex items-center justify-between">
        <h3 className="text-sm font-semibold text-white">
          ROC Curves — {split === 'seen' ? 'Seen Test (FFHQ vs StyleGAN)' : 'Unseen Test (DeepFakeFace)'}
        </h3>
      </div>

      <svg viewBox={`0 0 ${W} ${H}`} className="w-full">
        {[0, 0.25, 0.5, 0.75, 1].map((t) => {
          const x = padL + t * plotW;
          const y = padT + (1 - t) * plotH;
          return (
            <g key={t}>
              <line x1={padL} y1={y} x2={W - padR} y2={y} stroke="#1e293b" strokeWidth="1" />
              <line x1={x} y1={padT} x2={x} y2={padT + plotH} stroke="#1e293b" strokeWidth="1" />
              <text x={padL - 8} y={y + 4} textAnchor="end" fill="#94a3b8" fontSize="11">
                {t.toFixed(2)}
              </text>
              <text x={x} y={H - 16} textAnchor="middle" fill="#94a3b8" fontSize="11">
                {t.toFixed(2)}
              </text>
            </g>
          );
        })}

        <line
          x1={padL}
          y1={padT + plotH}
          x2={W - padR}
          y2={padT}
          stroke="#475569"
          strokeDasharray="4 4"
          strokeWidth="1.2"
        />

        {entries.map(([key, info]) => {
          const curve = info.roc_curves?.[split];
          if (!curve || !curve.fpr || !curve.tpr) return null;
          const points = curve.fpr
            .map((fpr, idx) => {
              const x = padL + fpr * plotW;
              const y = padT + (1 - curve.tpr[idx]) * plotH;
              return `${x.toFixed(1)},${y.toFixed(1)}`;
            })
            .join(' ');
          return (
            <polyline
              key={key}
              fill="none"
              stroke={SERIES_COLORS[key] || '#a78bfa'}
              strokeWidth="2.2"
              points={points}
            />
          );
        })}

        <text x={padL + plotW / 2} y={H - 2} textAnchor="middle" fill="#cbd5e1" fontSize="11">
          False Positive Rate
        </text>
      </svg>

      <div className="mt-2 flex flex-wrap gap-3 text-xs">
        {entries.map(([key, info]) => {
          const auc =
            split === 'seen' ? info.seen_test?.roc_auc : info.unseen_overall?.roc_auc;
          return (
            <div key={key} className="flex items-center gap-1.5 text-slate-300">
              <span
                className="h-2.5 w-2.5 rounded-full"
                style={{ backgroundColor: SERIES_COLORS[key] || '#a78bfa' }}
              />
              <span>
                {info.display_name} ({auc !== undefined && auc !== null ? auc.toFixed(3) : '—'})
              </span>
            </div>
          );
        })}
      </div>
    </div>
  );
}

