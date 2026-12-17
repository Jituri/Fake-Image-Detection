# Fake Image / Deepfake Detection Web Application (VeriFace Forensics)

An end-to-end internship project that classifies face images (`.jpg`, `.jpeg`, `.png`) and short videos (`.mp4`) as **Likely Authentic**, **Potentially Manipulated**, **Uncertain**, or **No face detected**, supported by frequency-domain (2D FFT & DCT) analysis, Grad-CAM / ViT Attention Rollout visual explanations, unseen-generator generalization testing, a FastAPI + SQLite backend, and a React + Vite + Tailwind CSS web interface.

> **Important Disclaimer:** All scores, labels, and heatmaps produced by this application are **statistical indicators of possible manipulation — never definitive proof** of authenticity or forgery.

---

## Key Features
- **Fair Preprocessing Pipeline:** Identical OpenCV **YuNet** face cropping, `256x256` resizing, and `quality=95` JPEG re-compression applied to all real and fake images to remove resolution and file-format shortcuts (`0` cross-split MD5 or perceptual `dhash` leakage).
- **Four Compared Models:**
  1. **Custom CNN** (`224x224`, 4-block baseline)
  2. **XceptionNet** (`legacy_xception`, `299x299`)
  3. **Vision Transformer** (`vit_small_patch16_224`, `224x224`)
  4. **XceptionNet + FFT/DCT Frequency Fusion** (`299x299` + 50 spectral features)
- **Visual Explainability:** Grad-CAM for CNN/Xception/Fusion models, Attention Rollout across 12 transformer blocks for ViT, and 2D FFT log-magnitude spectra.
- **Seen vs. Unseen Generalization Testing:** Models trained strictly on `Kaggle 140k` (`FFHQ` vs `StyleGAN`) are evaluated separately on unseen diffusion and face-swap manipulations (`OpenRL/DeepFakeFace`).
- **Full-Stack Web App:**
  - FastAPI backend with file type/size validation, immediate deletion of uploaded files after inference, MP4 frame sampling (up to 12 frames), and SQLite metadata history.
  - React + Vite + Tailwind CSS frontend with media analyzer, video per-frame timeline chart, interactive ROC model comparison dashboard, searchable history page, and about page.

---

## Datasets & Licenses

1. **Training / Validation / Seen Test — Kaggle `xhlulu/140k-real-and-fake-faces`**
   - URL: https://www.kaggle.com/datasets/xhlulu/140k-real-and-fake-faces
   - Contents: `70,000` real faces from NVIDIA **FFHQ** + `70,000` StyleGAN fake faces (from *1 Million Fake Faces*).
   - License: Listed on Kaggle as **"Other (specified in description)"** — inherits the terms of the underlying sources (NVIDIA FFHQ is released for non-commercial / research / educational use; Flickr portrait/copyright considerations apply). Used strictly for educational and research purposes.

2. **Unseen Generalization Test Only — Hugging Face `OpenRL/DeepFakeFace`**
   - URL: https://huggingface.co/datasets/OpenRL/DeepFakeFace
   - Contents: `120,000` images (`30,000` each): `wiki.zip` (real, IMDB-WIKI), `text2img.zip` (Stable Diffusion v1.5), `inpainting.zip` (Stable Diffusion Inpainting), and `insight.zip` (InsightFace).
   - License: **OpenRAIL** (`license: openrail` in the Hugging Face dataset card metadata; the accompanying repository/card body also references `apache-2.0` for project code). **Never used for training or threshold tuning.**

---

## Observed Results Summary

Models and decision thresholds were selected strictly on the **validation split (`n = 4,000`)**. Evaluation was run separately on **Seen Test (`n = 400`)** and **Unseen Test (`n = 750`: `300` `wiki_real` + `150` each of `text2img`, `inpainting`, `insight`)**.

### Validation (`n = 4,000`) & Seen Test (`n = 400`: `ffhq_real` vs `stylegan`)
| Model | Val Thr | Val F1 | Val ROC-AUC | Seen Acc | Seen Precision | Seen Recall | Seen F1 | Seen ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Custom CNN** | `0.43` | `0.7478` | `0.8072` | `72.75%` | `0.6920` | `0.8200` | `0.7506` | `0.8106` |
| **XceptionNet** | `0.65` | `0.9972` | `1.0000` | `99.25%` | `0.9900` | `0.9950` | `0.9925` | `1.0000` |
| **ViT-Small** | `0.48` | `0.9922` | `0.9996` | `99.50%` | `0.9950` | `0.9950` | `0.9950` | `0.9999` |
| **XceptionNet + FFT/DCT** | `0.58` | `0.9983` | `1.0000` | `99.75%` | `0.9950` | `1.0000` | `0.9975` | `1.0000` |
| **CLIP ViT-B/16 + FFT/DCT (Multi-Gen)** | `0.78` | `0.9920` | `0.9996` | `97.00%` | `0.9845` | `0.9550` | `0.9695` | `0.9973` |

### Unseen Generalization (`OpenRL/DeepFakeFace`, `n = 750`)
| Model | Unseen Overall F1 | Unseen Overall AUC | `text2img` AUC | `inpainting` AUC | `insight` AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Custom CNN** | `0.3844` | `0.5231` | `0.5867` | `0.4812` | `0.5013` |
| **ViT-Small** | `0.0713` | `0.5176` | `0.4443` | `0.5415` | `0.5670` |
| **XceptionNet** | `0.0175` | `0.4331` | `0.3621` | `0.4066` | `0.5306` |
| **XceptionNet + FFT/DCT** | `0.0511` | `0.4262` | `0.3608` | `0.3911` | `0.5266` |
| **CLIP ViT-B/16 + FFT/DCT (Multi-Gen)** | `0.4855` | `0.5217` | `0.3812` | `0.5891` | `0.5950` |

**Why Unseen Performance Drops (and How Multi-Generator Training Helps):** Models trained exclusively on `FFHQ vs StyleGAN` specialize in StyleGAN synthesis and frequency signatures (`0.0175–0.0511` unseen F1). Adding diverse real faces (`CelebA-HQ`) and diffusion fakes (`SDXL 1.0`) with a partially frozen `CLIP ViT-B/16 + FFT/DCT` backbone raised unseen F1 to `0.4855` (`52.0%` recall on `inpainting` and `51.3%` on `insight`), though unseen `SD v1.5` (`text2img`) remains challenging. See [reports/PROJECT_REPORT.md](reports/PROJECT_REPORT.md) for full analysis.

---

## Project Structure
```text
├── backend/
│   ├── app/                  # FastAPI routes, SQLite database, inference service
│   └── tests/                # Pytest suite (Phases 2–6: 15 tests)
├── data/                     # Raw datasets, metadata, preprocessed subset (gitignored)
├── frontend/                 # React + Vite + Tailwind CSS web app
├── models/                   # Saved *_best.pt checkpoints, YuNet ONNX, evaluation JSON
├── notebooks/                # Phase4_Colab_Training.ipynb (Google Colab T4 GPU)
├── reports/
│   ├── figures/              # EDA, FFT, training, ROC, confusion matrix, XAI plots
│   ├── PROJECT_REPORT.md
│   ├── PRESENTATION_OUTLINE.md
│   └── VIVA_QUESTIONS.md
├── src/
│   ├── data/                 # Download, EDA, YuNet face crop, preprocessing, transforms
│   ├── features/             # 2D FFT & 2D DCT frequency-domain feature extraction
│   ├── models/               # CustomCNN, XceptionDetector, ViTDetector, XceptionFreqFusion
│   ├── training/             # Dataset, metrics, training loop, Colab packaging, evaluator
│   └── explainability/       # Grad-CAM and ViT Attention Rollout
├── PROGRESS.md
├── requirements.txt
└── pyproject.toml
```

---

## Quick Start (Run Locally)

### 1. Backend Setup & Run
```powershell
.\.venv\Scripts\Activate.ps1
uvicorn backend.app.main:app --port 8000
```
*(Tip: avoid bare `--reload` from the project root so the file watcher does not scan `data/`.)*
API docs will be available at `http://127.0.0.1:8000/docs`.

### 2. Frontend Setup & Run
```powershell
cd frontend
npm install   # first time only
npm run dev
```
Open `http://localhost:5173` in your browser.

### 3. Run Automated Tests
```powershell
.\.venv\Scripts\pytest.exe -v
cd frontend; npm run build
```

---

## Additional Documentation
- [Project Report](reports/PROJECT_REPORT.md)
- [Presentation Outline](reports/PRESENTATION_OUTLINE.md)
- [Viva Questions & Answers](reports/VIVA_QUESTIONS.md)
- [Phase Progress Log](PROGRESS.md)
