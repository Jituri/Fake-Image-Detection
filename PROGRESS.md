# Project Progress — Fake Image / Deepfake Detection

Last updated: Phase 2 Complete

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
- [ ] **Phase 3: Preprocessing pipeline**
- [ ] **Phase 4: Train and compare models (Google Colab notebook + bring saved models back)**
- [ ] **Phase 5: Evaluation, unseen testing (`OpenRL/DeepFakeFace`), explainability (Grad-CAM, ViT attention rollout, FFT/DCT)**
- [ ] **Phase 6: FastAPI backend with SQLite history & pytest suite**
- [ ] **Phase 7: React + Vite + Tailwind CSS frontend connected to backend**
- [ ] **Phase 8: Final README, project report, presentation outline, and viva Q&A**

---

## How to Resume in a New Chat
1. Activate the virtual environment: `.\.venv\Scripts\Activate.ps1`
2. Check the next unchecked phase above in `PROGRESS.md`.

