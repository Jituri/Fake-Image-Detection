# Fake Image / Deepfake Detection Web Application

An end-to-end internship project to classify face images and short videos as **likely authentic** or **potentially manipulated**, with frequency-domain analysis, Grad-CAM / ViT Attention Rollout explainability, unseen-generator generalization testing, a FastAPI backend, and a React + Tailwind CSS web interface.

> **Disclaimer:** Results produced by this system are statistical indicators of possible manipulation, **never** definitive proof of authenticity or forgery.

## Project Structure
- `data/` — Raw datasets, metadata, and standardized preprocessed splits (excluded from git)
- `src/` — Reusable ML, frequency feature, training, and explainability modules
- `notebooks/` — Google Colab training notebooks (for GPU acceleration)
- `models/` — Saved model checkpoints, validation thresholds, and evaluation metrics
- `reports/figures/` — EDA charts, ROC curves, confusion matrices, and attention visualizations
- `backend/` — FastAPI REST API, SQLite history storage, and automated tests
- `frontend/` — React + Vite + Tailwind CSS web application

## Datasets (Licenses & Attribution)

1. **Training / Validation / Seen Test — Kaggle `xhlulu/140k-real-and-fake-faces`**
   - URL: https://www.kaggle.com/datasets/xhlulu/140k-real-and-fake-faces
   - Contents: 70,000 real faces from NVIDIA **FFHQ** + 70,000 StyleGAN fake faces (from *1 Million Fake Faces*).
   - License: Listed on Kaggle as **"Other (specified in description)"** — inherits the terms of the underlying sources (NVIDIA FFHQ is released for non-commercial / research / educational use; portrait/copyright restrictions from Flickr apply). Used strictly for educational/research purposes.

2. **Unseen Generalization Test Only — Hugging Face `OpenRL/DeepFakeFace`**
   - URL: https://huggingface.co/datasets/OpenRL/DeepFakeFace
   - Contents: 120,000 images (30,000 each): `wiki.zip` (real, IMDB-WIKI), `text2img.zip` (Stable Diffusion v1.5), `inpainting.zip` (Stable Diffusion Inpainting), `insight.zip` (InsightFace).
   - License: **OpenRAIL** (`license: openrail` in the Hugging Face dataset card metadata; the accompanying repository/card body also references `apache-2.0` for the project code). Never used for training or threshold tuning.

