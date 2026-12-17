# Viva / Internship Review Questions & Model Answers

---

### A. Datasets, Bias & Preprocessing

**Q1. Why did you use two separate datasets (`Kaggle 140k` and `OpenRL/DeepFakeFace`), and why was `OpenRL/DeepFakeFace` never used during training?**
> **Answer:** `Kaggle 140k` (`FFHQ` real vs `StyleGAN` fake) provides a clean, balanced training/validation/seen-test benchmark. `OpenRL/DeepFakeFace` contains completely different manipulation techniques—Stable Diffusion v1.5 (`text2img`), Stable Diffusion `inpainting`, and InsightFace (`insight`) against `wiki_real`. Keeping it strictly unseen lets us measure real-world generalization to new generators rather than memorization of StyleGAN.

**Q2. What bias did you discover during Exploratory Data Analysis (EDA), and how did you fix it?**
> **Answer:** In Phase 2 EDA, Kaggle images were all `256x256` JPEGs, whereas `OpenRL/DeepFakeFace` fake images were all `512x512` JPEGs and `wiki_real` contained mixed formats (`JPEG`, `PNG`, `GIF`) and wider portrait resolutions (`100–600 x 120–1028`). Without standardization, a model could cheat using resolution, file format, or torso background. We fixed this in Phase 3 by running **identical** OpenCV YuNet face detection, square cropping (`25%` margin), `256x256` resizing, and `quality=95` JPEG re-compression on every real and fake image.

**Q3. How did you prevent data leakage between train, validation, and test splits?**
> **Answer:** During preprocessing (`src/data/preprocess.py`), we processed `train -> valid -> test -> unseen_test` sequentially, computed exact `MD5` file hashes and perceptual `dhash` signatures, and rejected any duplicate across or within splits (`63` duplicate/leak candidates were dropped), verifying `0` cross-split MD5 and `0` cross-split `dhash` leakage.

**Q4. Why did you apply blur, noise, and random JPEG compression only to training images?**
> **Answer:** Real-world social media images are compressed and slightly degraded. Training-only augmentations improve robustness without corrupting validation/test evaluation benchmarks, which must remain deterministic.

---

### B. Models & Frequency-Domain Features

**Q5. Why compare a Custom CNN, XceptionNet, Vision Transformer (ViT), and Xception + Frequency features?**
> **Answer:**
> - **Custom CNN** is a lightweight from-scratch baseline (`1.56 MB`) showing what simple local convolutions achieve (`0.8106` seen AUC).
> - **XceptionNet** uses depthwise separable convolutions pretrained on ImageNet, making it very strong at capturing fine spatial synthesis textures (`1.0000` seen AUC).
> - **ViT-Small** splits images into `16x16` patches and models global relationships across the entire face via self-attention (`0.9999` seen AUC).
> - **XceptionNet + FFT/DCT** fuses spatial features (`2048`-dim) with `50` handcrafted spectral features (`32` radial 2D FFT bins + `16` 2D DCT bands + 2 energy ratios) to capture frequency artifacts invisible in RGB pixels.

**Q6. Why did you use Google Colab instead of training locally?**
> **Answer:** System inspection in Phase 1 confirmed this laptop has an Intel Core i3 CPU with integrated Intel HD Graphics 520 (`torch.cuda.is_available() == False`). Training 20,000 images across 4 deep networks on CPU would take days, whereas Colab's free T4 GPU trained all 4 models in ~20 minutes (`src/training/package_for_colab.py` handled zipping and importing the checkpoints back).

**Q7. Why did you tune the decision threshold on validation data only?**
> **Answer:** Tuning thresholds on test data leaks test labels into model selection and produces overly optimistic numbers. Selecting each model's optimal F1 threshold on the validation split (`0.43`, `0.65`, `0.48`, `0.58`) keeps seen and unseen test evaluations completely unbiased.

---

### C. Evaluation & Unseen Generalization

**Q8. Why did your models get ~99.5%–99.8% F1 on the seen test set, yet drop to ~0.43–0.52 ROC-AUC on `OpenRL/DeepFakeFace`?**
> **Answer:** This demonstrates **generator-family shift**. Our models trained solely on `FFHQ vs StyleGAN` learned StyleGAN-specific synthesis and high-frequency patterns. Diffusion models (`text2img`, `inpainting`) and InsightFace (`insight`) use completely different generation pipelines and exhibit steeper high-frequency spectral roll-off (observed in `fft_radial_profiles.png`). Consequently, the StyleGAN-specialized detectors classified most `DeepFakeFace` images as `Real`.

**Q9. How did Grad-CAM and ViT Attention Rollout help explain this drop?**
> **Answer:** In `explainability_showcase.png`, Xception Grad-CAM strongly highlighted the inner face region on seen `stylegan` images (`P(fake)=1.00`), whereas on unseen `text2img`, `inpainting`, and `insight` images, Grad-CAM drifted to outer hair/background borders (`P(fake)=0.00`). This visually confirms the model was looking for StyleGAN cues that were absent in diffusion/swap images.

**Q10. Why does your system say "indicators of possible manipulation, never definitive proof"?**
> **Answer:** As our unseen test proved, even a `99.8%` F1 detector can fail on new generative models, heavy re-compression, or unusual lighting. Treating model scores as probabilistic indicators—and adding an `"Uncertain"` label within `±0.12` of the threshold—prevents false accusations and promotes responsible human review.

---

### D. Explainability & Web Application Architecture

**Q11. Explain the difference between Grad-CAM and ViT Attention Rollout.**
> **Answer:** **Grad-CAM** computes gradients of the manipulation logit with respect to the last convolutional feature map (`conv4.pointwise` in Xception, `block4_conv` in Custom CNN), weighting channels by gradient importance to localize spatial evidence. **Attention Rollout** (for ViT, which has no 2D conv feature maps) hooks all 12 self-attention layers, adds residual identity matrices `(A + I)`, normalizes, multiplies attention matrices across layers, and maps the `[CLS]` token's attention back to the `14x14` patch grid.

**Q12. How does your backend handle videos, missing faces, and user privacy?**
> **Answer:**
> - **Videos (`.mp4`):** Samples up to `12` evenly spaced frames via OpenCV `VideoCapture`, runs YuNet + model inference per frame to plot a timeline chart, averages detected-face probabilities, and renders Grad-CAM/Rollout + FFT for the highest-risk frame.
> - **No Face:** If YuNet detects no face (`score_threshold=0.6`), the API returns `"No face detected"` cleanly instead of running a meaningless classification on background pixels.
> - **Privacy & Validation:** Files are checked for allowed extensions and size (`10 MB` image / `50 MB` video), saved to a UUID temp path, and deleted inside a `finally:` block right after inference. Only metadata is stored in SQLite (`predictions.db`).

