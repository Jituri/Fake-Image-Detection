import { useState, useEffect } from 'react';
import {
  UploadCloud,
  AlertTriangle,
  CheckCircle2,
  HelpCircle,
  UserX,
  Loader2,
  Trash2,
  Film,
  Image as ImageIcon,
} from 'lucide-react';
import { predictMedia } from '../api';
import VideoFrameChart from '../components/VideoFrameChart';

const MODEL_OPTIONS = [
  { key: 'clip_multigen', label: 'CLIP ViT-B/16 + FFT/DCT (Multi-Gen Recommended)' },
  { key: 'xception_freq', label: 'XceptionNet + FFT/DCT (StyleGAN-Focused)' },
  { key: 'xception', label: 'XceptionNet' },
  { key: 'vit', label: 'Vision Transformer (ViT-Small)' },
  { key: 'custom_cnn', label: 'Custom CNN (Baseline)' },
];

const MAX_IMAGE_BYTES = 10 * 1024 * 1024;
const MAX_VIDEO_BYTES = 50 * 1024 * 1024;

function getBadgeStyle(label) {
  switch (label) {
    case 'Likely Authentic':
      return {
        bg: 'bg-emerald-500/15 border-emerald-500/40 text-emerald-300',
        bar: 'bg-emerald-500',
        Icon: CheckCircle2,
      };
    case 'Potentially Manipulated':
      return {
        bg: 'bg-rose-500/15 border-rose-500/40 text-rose-300',
        bar: 'bg-rose-500',
        Icon: AlertTriangle,
      };
    case 'Uncertain':
      return {
        bg: 'bg-amber-500/15 border-amber-500/40 text-amber-300',
        bar: 'bg-amber-500',
        Icon: HelpCircle,
      };
    default:
      return {
        bg: 'bg-slate-700/40 border-slate-600 text-slate-300',
        bar: 'bg-slate-500',
        Icon: UserX,
      };
  }
}

export default function AnalyzePage({ availableModels, defaultModel = 'xception_freq' }) {
  const [file, setFile] = useState(null);
  const [mediaType, setMediaType] = useState(null);
  const [previewUrl, setPreviewUrl] = useState(null);
  const [modelKey, setModelKey] = useState(defaultModel);
  const [error, setError] = useState('');
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);

  useEffect(() => {
    if (defaultModel) setModelKey(defaultModel);
  }, [defaultModel]);

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
  }, [previewUrl]);

  function handleSelectFile(selected) {
    setError('');
    setResult(null);
    if (!selected) return;

    const lower = selected.name.toLowerCase();
    const isImg = lower.endsWith('.jpg') || lower.endsWith('.jpeg') || lower.endsWith('.png');
    const isVid = lower.endsWith('.mp4');

    if (!isImg && !isVid) {
      setError('Unsupported file type. Please choose a .jpg, .jpeg, .png image or .mp4 video.');
      setFile(null);
      setPreviewUrl(null);
      return;
    }

    if (isImg && selected.size > MAX_IMAGE_BYTES) {
      setError('Image exceeds the 10 MB size limit.');
      setFile(null);
      setPreviewUrl(null);
      return;
    }
    if (isVid && selected.size > MAX_VIDEO_BYTES) {
      setError('Video exceeds the 50 MB size limit.');
      setFile(null);
      setPreviewUrl(null);
      return;
    }

    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setFile(selected);
    setMediaType(isVid ? 'video' : 'image');
    setPreviewUrl(URL.createObjectURL(selected));
  }

  async function handleAnalyze() {
    if (!file || !mediaType) return;
    setLoading(true);
    setError('');
    try {
      const res = await predictMedia(file, mediaType, modelKey);
      setResult(res);
    } catch (err) {
      setError(err.message || 'Analysis failed.');
    } finally {
      setLoading(false);
    }
  }

  function handleReset() {
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setFile(null);
    setMediaType(null);
    setPreviewUrl(null);
    setResult(null);
    setError('');
  }

  const badge = result ? getBadgeStyle(result.label) : null;
  const faceImg = result?.face_data_url || result?.representative_face_data_url;
  const heatmapImg = result?.heatmap_data_url || result?.representative_heatmap_data_url;
  const fftImg = result?.fft_data_url || result?.representative_fft_data_url;

  return (
    <div className="space-y-6">
      <div className="grid gap-6 lg:grid-cols-12">
        {/* Upload & Controls Card */}
        <section className="lg:col-span-5 space-y-4 rounded-2xl border border-slate-800 bg-slate-900/70 p-5">
          <div>
            <h1 className="text-lg font-semibold text-white">Media Forensics Analyzer</h1>
            <p className="mt-1 text-xs text-slate-400">
              Upload a face image (.jpg / .png, max 10 MB) or short clip (.mp4, max 50 MB). Uploads are automatically deleted after processing.
            </p>
          </div>

          <label className="flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed border-slate-700 bg-slate-950/60 px-4 py-8 text-center transition hover:border-indigo-500">
            <UploadCloud className="mb-2 h-8 w-8 text-indigo-400" />
            <span className="text-sm font-medium text-slate-200">
              {file ? file.name : 'Click to select image or MP4 video'}
            </span>
            <span className="mt-1 text-xs text-slate-400">
              {file
                ? `${(file.size / (1024 * 1024)).toFixed(2)} MB • ${mediaType?.toUpperCase()}`
                : 'JPG, PNG up to 10 MB • MP4 up to 50 MB'}
            </span>
            <input
              type="file"
              accept=".jpg,.jpeg,.png,.mp4"
              className="hidden"
              onChange={(e) => handleSelectFile(e.target.files?.[0])}
            />
          </label>

          {previewUrl && (
            <div className="overflow-hidden rounded-xl border border-slate-800 bg-slate-950">
              <div className="flex items-center justify-between border-b border-slate-800 px-3 py-1.5 text-xs text-slate-400">
                <span className="flex items-center gap-1.5">
                  {mediaType === 'video' ? <Film className="h-3.5 w-3.5" /> : <ImageIcon className="h-3.5 w-3.5" />}
                  Local Preview
                </span>
                <button
                  onClick={handleReset}
                  className="flex items-center gap-1 text-slate-400 hover:text-rose-400 cursor-pointer"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                  Clear
                </button>
              </div>
              {mediaType === 'video' ? (
                <video src={previewUrl} controls className="max-h-56 w-full object-contain bg-black" />
              ) : (
                <img src={previewUrl} alt="Upload preview" className="max-h-56 w-full object-contain bg-black" />
              )}
            </div>
          )}

          <div>
            <label className="mb-1.5 block text-xs font-medium text-slate-300">
              Detection Model
            </label>
            <select
              value={modelKey}
              onChange={(e) => setModelKey(e.target.value)}
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-white focus:border-indigo-500 focus:outline-none"
            >
              {MODEL_OPTIONS.map((opt) => {
                const disabled = availableModels.length > 0 && !availableModels.includes(opt.key);
                return (
                  <option key={opt.key} value={opt.key} disabled={disabled}>
                    {opt.label} {disabled ? '(Unavailable)' : ''}
                  </option>
                );
              })}
            </select>
          </div>

          {error && (
            <div className="rounded-lg border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-300">
              {error}
            </div>
          )}

          <button
            onClick={handleAnalyze}
            disabled={!file || loading}
            className="flex w-full items-center justify-center gap-2 rounded-xl bg-indigo-600 px-4 py-2.5 text-sm font-semibold text-white transition hover:bg-indigo-500 disabled:cursor-not-allowed disabled:opacity-50 cursor-pointer"
          >
            {loading ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" />
                Analyzing Media...
              </>
            ) : (
              'Analyze Media'
            )}
          </button>
        </section>

        {/* Results Card */}
        <section className="lg:col-span-7 space-y-4 rounded-2xl border border-slate-800 bg-slate-900/70 p-5">
          {!result ? (
            <div className="flex h-full min-h-[280px] flex-col items-center justify-center text-center text-slate-400">
              <ScanPlaceholder />
            </div>
          ) : (
            <div className="space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div className={`inline-flex items-center gap-2 rounded-full border px-3.5 py-1.5 text-sm font-semibold ${badge.bg}`}>
                  <badge.Icon className="h-4 w-4" />
                  <span>{result.label}</span>
                </div>
                <div className="text-xs text-slate-400">
                  Model: <span className="font-medium text-slate-200">{result.model_display_name}</span>
                </div>
              </div>

              {result.score !== null && result.score !== undefined ? (
                <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-4 space-y-2">
                  <div className="flex items-baseline justify-between">
                    <span className="text-xs font-medium text-slate-400">
                      Estimated Manipulation Probability
                    </span>
                    <span className="text-2xl font-bold tabular-nums text-white">
                      {(result.score * 100).toFixed(1)}%
                    </span>
                  </div>
                  <div className="relative h-3 w-full overflow-hidden rounded-full bg-slate-800">
                    <div
                      className={`h-full transition-all duration-500 ${badge.bar}`}
                      style={{ width: `${Math.min(100, Math.max(2, result.score * 100))}%` }}
                    />
                    <div
                      title={`Validation threshold: ${(result.threshold * 100).toFixed(0)}%`}
                      className="absolute top-0 bottom-0 w-0.5 bg-white/80"
                      style={{ left: `${result.threshold * 100}%` }}
                    />
                  </div>
                  <div className="flex justify-between text-[11px] text-slate-400">
                    <span>0% (Authentic)</span>
                    <span>
                      Threshold: {(result.threshold * 100).toFixed(0)}% (±{Math.round(result.uncertainty_margin * 100)}% Uncertain band)
                    </span>
                    <span>100% (Manipulated)</span>
                  </div>
                </div>
              ) : (
                <div className="rounded-xl border border-slate-800 bg-slate-950/70 p-4 text-sm text-slate-300">
                  No frontal face was detected in this upload. Please try a clearer image or video frame where the face is visible.
                </div>
              )}

              {result.media_type === 'video' && (
                <div className="grid grid-cols-3 gap-2 text-center text-xs">
                  <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-2.5">
                    <div className="text-slate-400">Total Frames</div>
                    <div className="mt-0.5 text-base font-semibold text-white">{result.total_video_frames}</div>
                  </div>
                  <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-2.5">
                    <div className="text-slate-400">Sampled</div>
                    <div className="mt-0.5 text-base font-semibold text-white">{result.sampled_frames}</div>
                  </div>
                  <div className="rounded-lg border border-slate-800 bg-slate-950/70 p-2.5">
                    <div className="text-slate-400">Faces Found</div>
                    <div className="mt-0.5 text-base font-semibold text-white">{result.faces_detected_frames}</div>
                  </div>
                </div>
              )}

              {/* Explainability Visuals */}
              {(faceImg || heatmapImg || fftImg) && (
                <div className="grid gap-3 sm:grid-cols-3">
                  {faceImg && (
                    <div className="overflow-hidden rounded-xl border border-slate-800 bg-slate-950">
                      <img src={faceImg} alt="Standardized face crop" className="aspect-square w-full object-cover" />
                      <div className="px-2.5 py-1.5 text-center text-xs text-slate-300">
                        YuNet Face Crop (256x256)
                      </div>
                    </div>
                  )}
                  {heatmapImg && (
                    <div className="overflow-hidden rounded-xl border border-slate-800 bg-slate-950">
                      <img src={heatmapImg} alt="Model attention heatmap" className="aspect-square w-full object-cover" />
                      <div className="px-2.5 py-1.5 text-center text-xs text-slate-300">
                        {result.heatmap_method || 'Attention Map'}
                      </div>
                    </div>
                  )}
                  {fftImg && (
                    <div className="overflow-hidden rounded-xl border border-slate-800 bg-slate-950">
                      <img src={fftImg} alt="2D FFT spectrum" className="aspect-square w-full object-cover" />
                      <div className="px-2.5 py-1.5 text-center text-xs text-slate-300">
                        2D FFT Frequency Spectrum
                      </div>
                    </div>
                  )}
                </div>
              )}

              {/* Clear Non-Proof Disclaimer */}
              <div className="flex items-start gap-2.5 rounded-xl border border-amber-500/30 bg-amber-500/10 p-3 text-xs text-amber-200">
                <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
                <span>{result.disclaimer}</span>
              </div>
            </div>
          )}
        </section>
      </div>

      {result?.media_type === 'video' && result.frames?.length > 0 && (
        <VideoFrameChart frames={result.frames} threshold={result.threshold} />
      )}
    </div>
  );
}

function ScanPlaceholder() {
  return (
    <>
      <div className="mb-3 rounded-full border border-slate-800 bg-slate-950 p-4 text-slate-500">
        <ImageIcon className="h-7 w-7" />
      </div>
      <div className="text-sm font-medium text-slate-300">No analysis run yet</div>
      <p className="mt-1 max-w-sm text-xs text-slate-500">
        Select an image or MP4 clip and click &ldquo;Analyze Media&rdquo; to inspect the manipulation indicator score, Grad-CAM / ViT attention overlay, and 2D FFT spectrum.
      </p>
    </>
  );
}

