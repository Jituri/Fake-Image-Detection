import { useEffect, useState } from 'react';
import { AlertCircle, CheckCircle2 } from 'lucide-react';
import { fetchModelComparison } from '../api';
import RocChart from '../components/RocChart';

function fmt(val) {
  if (val === null || val === undefined) return '—';
  return Number(val).toFixed(4);
}

export default function ModelsPage() {
  const [data, setData] = useState(null);
  const [error, setError] = useState('');
  const [view, setView] = useState('seen');

  useEffect(() => {
    fetchModelComparison()
      .then(setData)
      .catch((e) => setError(e.message || 'Failed to load model comparison'));
  }, []);

  if (error) {
    return (
      <div className="rounded-xl border border-rose-500/40 bg-rose-500/10 p-4 text-sm text-rose-300">
        {error}
      </div>
    );
  }
  if (!data) {
    return <div className="text-sm text-slate-400">Loading evaluation metrics...</div>;
  }

  const models = data.models || {};
  const recommended = data.recommended_model_by_validation;
  const entries = Object.entries(models);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="text-xl font-semibold text-white">Model Comparison &amp; Generalization</h1>
          <p className="text-xs text-slate-400">
            Thresholds and model selection were fixed on validation data only. Seen ({data.sample_counts?.seen_test_n || 400}) and Unseen ({data.sample_counts?.unseen_test_n || 750}) splits are reported separately.
          </p>
        </div>

        <div className="flex rounded-xl border border-slate-800 bg-slate-900 p-1 text-xs">
          {[
            { id: 'seen', label: 'Seen Test (StyleGAN)' },
            { id: 'unseen', label: 'Unseen Overall (DeepFakeFace)' },
            { id: 'manip', label: 'Unseen Per-Manipulation' },
          ].map((tab) => (
            <button
              key={tab.id}
              onClick={() => setView(tab.id)}
              className={`rounded-lg px-3 py-1.5 font-medium transition cursor-pointer ${
                view === tab.id ? 'bg-indigo-600 text-white' : 'text-slate-300 hover:text-white'
              }`}
            >
              {tab.label}
            </button>
          ))}
        </div>
      </div>

      {view !== 'manip' ? (
        <div className="overflow-x-auto rounded-2xl border border-slate-800 bg-slate-900/70">
          <table className="min-w-full text-left text-xs sm:text-sm">
            <thead className="border-b border-slate-800 bg-slate-950/60 text-slate-400">
              <tr>
                <th className="px-4 py-3 font-medium">Model</th>
                <th className="px-4 py-3 font-medium">Val Thr</th>
                <th className="px-4 py-3 font-medium">Accuracy</th>
                <th className="px-4 py-3 font-medium">Precision</th>
                <th className="px-4 py-3 font-medium">Recall</th>
                <th className="px-4 py-3 font-medium">F1-Score</th>
                <th className="px-4 py-3 font-medium">ROC-AUC</th>
                <th className="px-4 py-3 font-medium">Confusion Matrix [[TN,FP],[FN,TP]]</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {entries.map(([key, info]) => {
                const m = view === 'seen' ? info.seen_test : info.unseen_overall;
                const isBest = key === recommended;
                return (
                  <tr key={key} className="hover:bg-slate-800/30">
                    <td className="px-4 py-3 font-medium text-white">
                      <div className="flex items-center gap-2">
                        <span>{info.display_name}</span>
                        {isBest && (
                          <span className="inline-flex items-center gap-1 rounded-full bg-indigo-500/20 px-2 py-0.5 text-[10px] font-semibold text-indigo-300">
                            <CheckCircle2 className="h-3 w-3" /> Best Val
                          </span>
                        )}
                      </div>
                    </td>
                    <td className="px-4 py-3 tabular-nums text-slate-300">{info.val_threshold}</td>
                    <td className="px-4 py-3 tabular-nums text-slate-200">{fmt(m?.accuracy)}</td>
                    <td className="px-4 py-3 tabular-nums text-slate-200">{fmt(m?.precision)}</td>
                    <td className="px-4 py-3 tabular-nums text-slate-200">{fmt(m?.recall)}</td>
                    <td className="px-4 py-3 tabular-nums font-semibold text-white">{fmt(m?.f1)}</td>
                    <td className="px-4 py-3 tabular-nums font-semibold text-indigo-300">{fmt(m?.roc_auc)}</td>
                    <td className="px-4 py-3 font-mono text-xs text-slate-400">
                      {JSON.stringify(m?.confusion_matrix)}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      ) : (
        <div className="overflow-x-auto rounded-2xl border border-slate-800 bg-slate-900/70">
          <table className="min-w-full text-left text-xs sm:text-sm">
            <thead className="border-b border-slate-800 bg-slate-950/60 text-slate-400">
              <tr>
                <th className="px-4 py-3 font-medium">Model</th>
                <th className="px-4 py-3 font-medium">text2img AUC / F1</th>
                <th className="px-4 py-3 font-medium">inpainting AUC / F1</th>
                <th className="px-4 py-3 font-medium">insight AUC / F1</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {entries.map(([key, info]) => {
                const um = info.unseen_by_manipulation || {};
                return (
                  <tr key={key} className="hover:bg-slate-800/30">
                    <td className="px-4 py-3 font-medium text-white">{info.display_name}</td>
                    {['text2img', 'inpainting', 'insight'].map((mName) => (
                      <td key={mName} className="px-4 py-3 tabular-nums text-slate-200">
                        {fmt(um[mName]?.roc_auc)} / {fmt(um[mName]?.f1)}{' '}
                        <span className="text-xs text-slate-400">
                          (Rec: {fmt(um[mName]?.fake_detection_rate)})
                        </span>
                      </td>
                    ))}
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}

      {/* ROC Curves Side by Side */}
      <div className="grid gap-6 md:grid-cols-2">
        <RocChart models={models} split="seen" />
        <RocChart models={models} split="unseen" />
      </div>

      {/* Scientific Explanation Callout */}
      <div className="flex items-start gap-3 rounded-2xl border border-slate-800 bg-slate-900/70 p-4 text-xs sm:text-sm text-slate-300">
        <AlertCircle className="mt-0.5 h-5 w-5 shrink-0 text-amber-400" />
        <div className="space-y-1">
          <div className="font-semibold text-white">Why Unseen Diffusion &amp; Face-Swap Generalization Drops</div>
          <p className="text-slate-400">
            All four models were trained strictly on Kaggle&apos;s <code className="text-slate-200">FFHQ vs StyleGAN</code> subset, where XceptionNet, ViT-Small, and Xception+FFT achieved 0.9999–1.000 ROC-AUC. On <code className="text-slate-200">OpenRL/DeepFakeFace</code> (unseen Stable Diffusion v1.5 <code className="text-slate-200">text2img</code>, <code className="text-slate-200">inpainting</code>, and <code className="text-slate-200">insight</code> face-swap), ROC-AUC drops near 0.43–0.59 because diffusion generators produce different spectral roll-offs and do not share StyleGAN upsampling artifacts. This highlights why model scores are indicators, never definitive proof.
          </p>
        </div>
      </div>
    </div>
  );
}

