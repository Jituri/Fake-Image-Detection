import { ShieldCheck, Cpu, Database, AlertTriangle } from 'lucide-react';

export default function AboutPage() {
  return (
    <div className="space-y-6">
      <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-6">
        <h1 className="text-xl font-semibold text-white">About VeriFace Forensics</h1>
        <p className="mt-2 text-sm text-slate-300 leading-relaxed">
          VeriFace Forensics is an educational deepfake and AI-generated face detection application built step by step to examine both spatial facial cues and frequency-domain (2D FFT &amp; 2D DCT) artifacts, alongside visual explainability via Grad-CAM and Vision Transformer Attention Rollout.
        </p>
      </div>

      <div className="grid gap-4 md:grid-cols-2">
        <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5 space-y-2">
          <div className="flex items-center gap-2 text-sm font-semibold text-white">
            <Cpu className="h-4 w-4 text-indigo-400" />
            <span>Pipeline &amp; Fairness Safeguards</span>
          </div>
          <ul className="list-disc pl-5 text-xs sm:text-sm text-slate-400 space-y-1.5">
            <li>Identical YuNet face detection, square cropping, 256x256 resizing, and JPEG re-compression for real and fake images so models do not learn file-format shortcuts.</li>
            <li>Cross-split MD5 and perceptual hash (dhash) deduplication prevents train/validation/test leakage.</li>
            <li>4 compared architectures: Custom CNN, XceptionNet, ViT-Small, and XceptionNet + 50-dim FFT/DCT fusion.</li>
            <li>Video clips sample evenly spaced frames, score each face, and highlight the highest-risk frame.</li>
          </ul>
        </div>

        <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5 space-y-2">
          <div className="flex items-center gap-2 text-sm font-semibold text-white">
            <Database className="h-4 w-4 text-indigo-400" />
            <span>Datasets &amp; Licensing</span>
          </div>
          <ul className="list-disc pl-5 text-xs sm:text-sm text-slate-400 space-y-1.5">
            <li>
              <strong className="text-slate-200">Training / Seen Test:</strong> Kaggle <code className="text-slate-300">xhlulu/140k-real-and-fake-faces</code> (FFHQ real + StyleGAN fake; Kaggle &ldquo;Other&rdquo; non-commercial research terms).
            </li>
            <li>
              <strong className="text-slate-200">Unseen Generalization Test:</strong> Hugging Face <code className="text-slate-300">OpenRL/DeepFakeFace</code> (<code className="text-slate-300">wiki_real</code>, Stable Diffusion <code className="text-slate-300">text2img</code>, <code className="text-slate-300">inpainting</code>, and <code className="text-slate-300">insight</code>; OpenRAIL license). Never used for training or threshold tuning.
            </li>
          </ul>
        </div>

        <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5 space-y-2">
          <div className="flex items-center gap-2 text-sm font-semibold text-white">
            <ShieldCheck className="h-4 w-4 text-emerald-400" />
            <span>Privacy &amp; File Handling</span>
          </div>
          <p className="text-xs sm:text-sm text-slate-400 leading-relaxed">
            Uploaded images and MP4 clips are validated for extension and size, processed temporarily, and automatically deleted immediately after inference completes. Only prediction metadata (filename, model, label, score, timestamp) is stored in SQLite.
          </p>
        </div>

        <div className="rounded-2xl border border-amber-500/30 bg-amber-500/10 p-5 space-y-2">
          <div className="flex items-center gap-2 text-sm font-semibold text-amber-200">
            <AlertTriangle className="h-4 w-4 text-amber-400" />
            <span>Ethical &amp; Technical Limitations</span>
          </div>
          <p className="text-xs sm:text-sm text-amber-100/80 leading-relaxed">
            Automated detectors can fail under heavy compression, lighting changes, or unseen generative models (as shown in our OpenRL/DeepFakeFace benchmark). Always treat scores and heatmaps as supporting indicators, never as standalone legal or factual proof.
          </p>
        </div>
      </div>
    </div>
  );
}

