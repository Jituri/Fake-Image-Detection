# Project Progress — Fake Image / Deepfake Detection

Last updated: All 8 Phases Complete!

## Project Goal
Build an end-to-end web application that classifies face images (`.jpg`/`.png`) and short videos (`.mp4`) as **likely authentic** or **potentially manipulated**, with frequency-domain analysis, Grad-CAM / ViT Attention Rollout visual explanations, unseen-generator generalization testing, a FastAPI backend with SQLite history, and a React + Tailwind CSS frontend.

> **Core Principle:** Results are statistical indicators of possible manipulation — never definitive proof.

---

## System Check (Phase 1)
- **OS:** Windows
- **CPU:** Intel(R) Core(TM) i3-6100U @ 2.30GHz (2 cores, 4 threads)
- **RAM:** 7.9 GB
- **GPU:** Intel(R) HD Graphics 520 (`torch.cuda.is_available() == False`, no NVIDIA GPU)
  - **Decision:** Local machine will handle data exploration, preprocessing tests, FastAPI backend, React frontend, and lightweight CPU inference. **Model training (Phase 4)** will use a **Google Colab** notebook with a free GPU, and we will download the saved weights back into `models/`.
- **Python:** 3.13.3 (`.\.venv\Scripts\python.exe`)
- **Node.js / npm:** `v24.18.1` / `11.16.0`
- **Git:** `2.55.0`
- **Disk Space:**
  - `C:` ~2.39 GB free (keep clear of datasets, caches, and virtual environments!)
  - `D:` ~27.81 GB free (project workspace & `.venv`)
  - `E:` ~209.27 GB free (recommended if extra space is needed for large raw downloads)

---

## Phase Status

- [x] **Phase 1: Plan, system check, folders, and environment**
  - Created project directory layout (`data/`, `src/`, `notebooks/`, `models/`, `reports/figures/`, `backend/`, `frontend/`)
  - Created `.gitignore` (excludes `.env`, tokens, `.venv/`, `data/raw/`, `data/processed/`, model checkpoints, SQLite DBs, `node_modules/`)
  - Created `.env.example`, starter `README.md`, and `requirements.txt`
  - Created `.venv` and installed & verified `torch 2.15.0+cpu`, `timm 1.0.32`, `cv2 5.1.0`, `sklearn 1.10.0`, `fastapi 0.168.0`, `kaggle 2.2.5`, `huggingface_hub 2.7.0`, `imagehash`, `pytest`, etc.
  - Note: Added `six>=1.16.0` to `requirements.txt` after initial import test caught a missing transitive dependency in `kaggle 2.2.5`.
- [x] **Phase 2: Download datasets and exploratory data analysis (EDA) with charts**
  - Verified and recorded dataset licenses in `README.md`:
    - Kaggle `xhlulu/140k-real-and-fake-faces`: "Other (specified in description)" (FFHQ non-commercial/research + StyleGAN 1M Fake Faces)
    - Hugging Face `OpenRL/DeepFakeFace`: `openrail` (`apache-2.0` noted for accompanying code)
  - Downloaded and verified all 260,000 images:
    - Kaggle 140k: 50k/50k train, 10k/10k valid, 10k/10k test (140,000 total)
    - DeepFakeFace: 30k each in `wiki`, `text2img`, `inpainting`, `insight` (120,000 total)
  - Ran `src/data/eda.py --sample-per-group 500` (5,000 inspected images across 10 groups):
    - 0 corrupt images, 0 exact MD5 duplicates, 0 cross-split leakage in sample
    - 76 `dhash` pairs inside `deepfakeface` (`real` + `fake` pairs from `wiki` images modified by `inpainting`/`insight`)
    - Key bias discovery: Kaggle 140k images are uniformly `256x256` JPEG, whereas DeepFakeFace `wiki_real` has mixed formats (`482 JPEG, 17 PNG, 1 GIF`) and varying resolutions (`100-600 x 120-1028`) while `text2img`/`inpainting`/`insight` are all `512x512` JPEG — confirming why identical face cropping, resizing, and JPEG re-compression in Phase 3 is essential.
  - Saved metadata CSVs to `data/metadata/` and charts to `reports/figures/eda_*.png`
  - Unit tested with `backend/tests/test_phase2_data.py` (`1 passed`)
- [x] **Phase 3: Preprocessing pipeline**
  - Built `src/data/face_crop.py` using OpenCV `FaceDetectorYN` (YuNet ONNX, 227 KB, downloaded to `models/face_detection_yunet_2023mar.onnx` — chosen because OpenCV `5.1.0` removed `CascadeClassifier` and YuNet achieved 179/180 face detections on sample images).
  - Built `src/data/transforms.py` with training-only augmentations (horizontal flip, random JPEG quality 60–95, Gaussian blur, Gaussian noise) and deterministic eval transforms.
  - Built `src/features/frequency.py` (2D FFT log-magnitude spectrum, 32-bin radial FFT profile, 16-bin 2D DCT energy bands, 50-dim frequency feature vector, and PNG spectrum renderer).
  - Built and ran `src/data/preprocess.py` (`data/processed/subset_20k/`):
    - `34,000` standardized `256x256` JPEG (`quality=95`) face crops: `20,000` train (`10k/10k`), `4,000` valid (`2k/2k`), `4,000` seen test (`2k/2k`), `6,000` unseen test (`3,000 wiki_real` + `1,000 text2img` + `1,000 inpainting` + `1,000 insight`).
    - Verified `0` corrupt files kept, `0` cross-split MD5 leakage, and `0` cross-split `dhash` leakage (`63` duplicate/leak candidates and `80` no-face images skipped automatically).
  - Saved visual figures: `reports/figures/preprocessing_and_fft_examples.png` and `reports/figures/fft_radial_profiles.png`.
  - Full `pytest` suite: `5 passed` (`test_phase2_data.py` + `test_phase3_preprocess.py`).
- [x] **Phase 4: Train and compare models (Google Colab notebook + bring saved models back)**
  - Built 5 architectures in `src/models/architectures.py`: `CustomCNN` (224x224), `XceptionDetector` (`legacy_xception`, 299x299), `ViTDetector` (`vit_small_patch16_224`, 224x224), `XceptionFreqFusion` (Xception + 50-dim FFT/DCT features), and `CLIPFreqDetector` (`clip_multigen`: `vit_base_patch16_clip_224` + 50-dim FFT/DCT features).
  - Trained initial 4 models on Colab T4 GPU (`20,000` train / `4,000` valid) and imported locally:
    - `custom_cnn`: Acc `72.18%`, Prec `0.6838`, Rec `0.8250`, F1 `0.7478`, ROC-AUC `0.8072` (`thr=0.43`)
    - `vit`: Acc `99.22%`, Prec `0.9940`, Rec `0.9905`, F1 `0.9922`, ROC-AUC `0.9996` (`thr=0.48`)
    - `xception`: Acc `99.72%`, Prec `0.9990`, Rec `0.9955`, F1 `0.9972`, ROC-AUC `1.0000` (`thr=0.65`)
    - `xception_freq`: Acc `99.82%`, Prec `0.9980`, Rec `0.9985`, F1 `0.9983`, ROC-AUC `1.0000` (`thr=0.58`)
  - Trained Phase 4B Multi-Generator upgrade (`clip_multigen`) in Colab on `FFHQ + CelebA-HQ` (real) vs `StyleGAN + SDXL 1.0` (fake) (`24,000` train / `4,000` valid, never touching `OpenRL/DeepFakeFace`):
    - `clip_multigen`: Val Acc `99.20%`, Prec `0.9950`, Rec `0.9890`, F1 `0.9920`, ROC-AUC `0.9996` (`thr=0.78`); Unseen `OpenRL/DeepFakeFace` F1 improved from `0.0511` (`xception_freq`) to `0.4855` (`inpainting` AUC `0.5891` / `52.0%` recall, `insight` AUC `0.5950` / `51.3%` recall).
  - Full `pytest` suite verified.
- [x] **Phase 5: Evaluation, unseen testing (`OpenRL/DeepFakeFace`), explainability (Grad-CAM, ViT attention rollout, FFT/DCT)**
  - Built `src/explainability/gradcam.py` (Grad-CAM for CNN/Xception/Fusion + heatmap overlay) and `src/explainability/attention_rollout.py` (Attention Rollout across all 12 ViT blocks).
  - Built and ran `src/training/evaluate.py --seen-per-class 200 --unseen-real 300 --unseen-per-fake 150` (`400` seen test + `750` unseen test images, using frozen validation thresholds):
    - **Seen Test (`n=400`, FFHQ vs StyleGAN):** `Xception+Freq` F1 `0.9975` / AUC `1.0000`; `ViT-Small` F1 `0.9950` / AUC `0.9999`; `XceptionNet` F1 `0.9925` / AUC `1.0000`; `Custom CNN` F1 `0.7506` / AUC `0.8106`.
    - **Unseen Test (`n=750`, `OpenRL/DeepFakeFace`: `wiki_real` vs `text2img`, `inpainting`, `insight`):** Generalization dropped sharply across all models (Overall AUC: `Custom CNN` `0.5231`, `ViT-Small` `0.5176`, `XceptionNet` `0.4331`, `Xception+Freq` `0.4262`).
    - **Key Finding:** Models trained exclusively on StyleGAN vs FFHQ overfit to StyleGAN synthesis/frequency signatures and FFHQ domain statistics, missing diffusion (`text2img`, `inpainting`) and InsightFace (`insight`) artifacts — demonstrating why AI detectors are statistical indicators, not definitive proof, and why multi-generator training is needed for real-world generalization.
  - Saved `models/evaluation_report.json` and 4 figures in `reports/figures/` (`eval_roc_seen_vs_unseen.png`, `eval_confusion_matrices.png`, `eval_generalization_bar.png`, `explainability_showcase.png`).
  - Tested with `backend/tests/test_phase5_eval_xai.py` (`3 passed`).
- [x] **Phase 6: FastAPI backend with SQLite history & pytest suite**
  - Built `backend/app/config.py`, `backend/app/schemas.py`, `backend/app/database.py` (SQLite persistence in `backend/predictions.db`), `backend/app/services/inference.py`, and `backend/app/main.py`.
  - Implemented endpoints:
    - `GET /api/health` & `GET /api/models/comparison`
    - `POST /api/predict/image` (`.jpg`/`.jpeg`/`.png`, <=10 MB, YuNet face detection, "No face detected" & "Uncertain" states, Grad-CAM / ViT Attention Rollout, 2D FFT spectrum, disclaimer, auto-delete upload)
    - `POST /api/predict/video` (`.mp4`, <=50 MB, uniform frame sampling up to 12 frames, per-frame scores + overall score + representative frame visuals, auto-delete upload)
    - `GET /api/history`, `DELETE /api/history/{id}`, `DELETE /api/history`
  - Verified with `backend/tests/test_phase6_api.py` (`4 passed`) and live `uvicorn` HTTP smoke check.
- [x] **Phase 7: React + Vite + Tailwind CSS frontend connected to backend**
  - Scaffolded Vite + React 18 + Tailwind CSS v4 app in `frontend/` (`npm install` + `npm run build` passed in `8.47s`, `0` errors).
  - Built `frontend/src/api.js`, `Navbar.jsx`, `AnalyzePage.jsx` (client-side `.jpg`/`.png`/`.mp4` validation & size limits, model selector, result badges for `Likely Authentic` / `Potentially Manipulated` / `Uncertain` / `No face detected`, Grad-CAM/Attention Rollout + 2D FFT visuals, non-proof disclaimer), `VideoFrameChart.jsx` (interactive SVG per-frame timeline), `ModelsPage.jsx` (seen vs unseen tables, per-manipulation breakdown, interactive SVG ROC curves), `HistoryPage.jsx` (SQLite history search & delete), and `AboutPage.jsx`.
  - Verified live Vite `/api` proxy -> FastAPI `uvicorn` integration.
- [x] **Phase 8: Final README, project report, presentation outline, and viva Q&A**
  - Finalized `README.md` with setup instructions, verified dataset licenses, observed seen/unseen metrics, and non-proof disclaimer.
  - Created `reports/PROJECT_REPORT.md`, `reports/PRESENTATION_OUTLINE.md` (12-slide deck), and `reports/VIVA_QUESTIONS.md` (12 Q&As grounded in observed project results).
  - Final verification: `pytest -v` (`15 passed`) and `frontend` production build (`npm run build`).

---

## How to Resume in a New Chat
1. Activate the virtual environment: `.\.venv\Scripts\Activate.ps1`
2. Check the next unchecked phase above in `PROGRESS.md`.

