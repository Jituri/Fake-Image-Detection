# Presentation Deck Outline (12 Slides)

Recommended duration: **10–12 minutes**

---

### Slide 1: Title & Problem Statement
- **Title:** VeriFace Forensics — Deepfake & AI-Generated Face Detection
- **Key Points:**
  - Generative AI (GANs, Diffusion) makes realistic fake portraits easy to create.
  - Misuse causes misinformation, fraud, and impersonation.
  - Goal: Build an explainable web tool that flags **indicators** of manipulation (never definitive proof).
- **Speaker Note:** Emphasize early that forensic detectors output probabilities, not certainty.

### Slide 2: System Overview & Tech Stack
- **Key Points:**
  - ML: PyTorch, `timm` (`legacy_xception`, `vit_small_patch16_224`), OpenCV YuNet, scikit-learn.
  - Training: Google Colab T4 GPU (local i3 laptop has no NVIDIA GPU).
  - Backend: FastAPI + SQLite; Frontend: React + Vite + Tailwind CSS.

### Slide 3: Datasets & Exploratory Data Analysis (EDA)
- **Visual:** `reports/figures/eda_class_distribution.png` & `eda_resolution_and_filesize.png`
- **Key Points:**
  - Seen Train/Val/Test: Kaggle `140k-real-and-fake-faces` (`FFHQ` real vs `StyleGAN` fake, all `256x256` JPEG).
  - Unseen Test Only: Hugging Face `OpenRL/DeepFakeFace` (`wiki_real`, `text2img`, `inpainting`, `insight`).
  - **Bias Discovered:** `wiki_real` had mixed PNG/GIF/JPEG and portrait framing (`100–600 x 120–1028`), while fakes were all `512x512` JPEG.

### Slide 4: Anti-Bias Preprocessing & Data Hygiene
- **Visual:** `reports/figures/preprocessing_and_fft_examples.png`
- **Key Points:**
  - Identical YuNet face crop + `256x256` resize + JPEG `quality=95` re-compression for ALL images.
  - Balanced starter subset: `20,000` train, `4,000` val, `4,000` seen test, `6,000` unseen test.
  - Deduplication removed `63` duplicates/leaks -> `0` cross-split MD5 or `dhash` leakage.
  - Training-only augmentations: flips, JPEG compression (`60–95`), blur, Gaussian noise.

### Slide 5: Frequency-Domain (FFT & DCT) Feature Engineering
- **Visual:** `reports/figures/fft_radial_profiles.png`
- **Key Points:**
  - Spatial RGB pixels miss subtle upsampling/spectral artifacts.
  - Extracted a `50`-dim feature vector: `32` radial 2D FFT bins + `16` 2D DCT bands + 2 high/low ratios.
  - Radial profile plot previewed domain differences between `FFHQ/StyleGAN` and `DeepFakeFace`.

### Slide 6: Compared Model Architectures
- **Visual:** `reports/figures/model_comparison_val.png`
- **Key Points:**
  - `Custom CNN` (4-block baseline from scratch, `224x224`)
  - `XceptionNet` (transfer learning depthwise-separable CNN, `299x299`)
  - `ViT-Small` (`vit_small_patch16_224`, 12 self-attention blocks, `224x224`)
  - `XceptionNet + FFT/DCT` (`2048` visual + `128` spectral MLP fusion)
  - Thresholds tuned strictly on validation data (`0.43`, `0.65`, `0.48`, `0.58`).

### Slide 7: Seen Test Performance (FFHQ vs StyleGAN)
- **Visual:** `reports/figures/eval_roc_seen_vs_unseen.png` (left panel) & `eval_confusion_matrices.png`
- **Key Points:**
  - `Custom CNN`: `75.06%` F1, `0.8106` ROC-AUC.
  - `XceptionNet`: `99.25%` F1, `1.0000` ROC-AUC.
  - `ViT-Small`: `99.50%` F1, `0.9999` ROC-AUC.
  - `XceptionNet + FFT/DCT`: `99.75%` F1, `1.0000` ROC-AUC (`199/200` real, `200/200` fake).

### Slide 8: Unseen Generalization Test (`OpenRL/DeepFakeFace`)
- **Visual:** `reports/figures/eval_generalization_bar.png`
- **Key Points:**
  - Tested on unseen `text2img` (SD v1.5), `inpainting`, and `insight` (InsightFace) vs `wiki_real`.
  - Overall AUC dropped to `0.5231` (Custom CNN), `0.5176` (ViT), `0.4331` (Xception), `0.4262` (Xception+Freq).
  - **Why:** StyleGAN-trained models overfit to GAN-specific spatial/frequency signatures and fail to transfer directly to diffusion or face-swap generators.

### Slide 9: Visual Explainability (Grad-CAM & ViT Attention Rollout)
- **Visual:** `reports/figures/explainability_showcase.png`
- **Key Points:**
  - Grad-CAM highlights manipulated facial regions on seen StyleGAN faces (`P(fake)=1.00`).
  - On unseen diffusion/swap images, attention drifts toward borders (`P(fake)=0.00`), visually explaining *why* unseen recall dropped.
  - ViT Attention Rollout aggregates `[CLS]` attention across all 12 blocks.

### Slide 10: Web Application & Live Demo Walkthrough
- **Visual:** Screenshots or live run of `http://localhost:5173`
- **Key Points:**
  - Upload `.jpg`/`.png` (`<=10 MB`) or `.mp4` (`<=50 MB`) with instant validation & auto-deletion after inference.
  - 4 honest output states: `Likely Authentic`, `Potentially Manipulated`, `Uncertain` (`±0.12` band), and `No face detected`.
  - Video mode samples 12 frames and plots a per-frame probability chart.
  - Model Comparison, SQLite History, and About pages.

### Slide 11: Testing & Engineering Reliability
- **Key Points:**
  - `15` automated `pytest` tests covering EDA, face cropping, transforms, FFT/DCT, deduplication, model forward passes, Grad-CAM, ViT Rollout, FastAPI validation, video sampling, and upload cleanup.
  - Frontend production bundle verified (`npm run build`: `0` errors) and live proxy tested.

### Slide 12: Key Takeaways & Future Scope
- **Key Points:**
  - Never trust high validation accuracy on one generator alone—always test on unseen generators.
  - Always present forensic predictions as probabilistic indicators with explainability.
  - Future: Multi-generator training (GAN + Diffusion + Face-Swap) and temporal video modeling.

