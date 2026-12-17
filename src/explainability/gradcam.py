"""Grad-CAM visual explanation for CNN-based deepfake detectors."""

from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class GradCAM:
    """Computes Grad-CAM heatmaps for models exposing get_cam_target_layer()."""

    def __init__(self, model: nn.Module, target_layer: nn.Module | None = None) -> None:
        self.model = model
        self.target_layer = target_layer or model.get_cam_target_layer()
        self._activations: torch.Tensor | None = None
        self._gradients: torch.Tensor | None = None
        self._handles: list = []

    def _register_hooks(self) -> None:
        def fwd_hook(_mod, _inp, out):
            self._activations = out.detach()

        def bwd_hook(_mod, _grad_in, grad_out):
            self._gradients = grad_out[0].detach()

        self._handles.append(self.target_layer.register_forward_hook(fwd_hook))
        self._handles.append(self.target_layer.register_full_backward_hook(bwd_hook))

    def _remove_hooks(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def generate(
        self,
        input_tensor: torch.Tensor,
        freq_tensor: torch.Tensor | None = None,
    ) -> tuple[np.ndarray, float]:
        """Return (heatmap_01 [H, W], predicted_fake_prob)."""
        self.model.eval()
        self._activations = None
        self._gradients = None
        self._register_hooks()
        try:
            x = input_tensor.clone().detach().requires_grad_(True)
            self.model.zero_grad(set_to_none=True)
            if freq_tensor is not None:
                logit = self.model(x, freq_tensor)
            else:
                logit = self.model(x)
            prob = float(torch.sigmoid(logit).item())
            # Explain the model's positive (manipulation) logit
            logit.sum().backward()

            if self._activations is None or self._gradients is None:
                raise RuntimeError("Grad-CAM hooks did not capture activations/gradients.")

            weights = self._gradients.mean(dim=(2, 3), keepdim=True)
            cam = (weights * self._activations).sum(dim=1, keepdim=True)
            cam = F.relu(cam)
            cam = F.interpolate(
                cam,
                size=(input_tensor.shape[2], input_tensor.shape[3]),
                mode="bilinear",
                align_corners=False,
            )
            cam_np = cam.squeeze().cpu().numpy()
            c_min, c_max = float(cam_np.min()), float(cam_np.max())
            if c_max - c_min > 1e-8:
                cam_np = (cam_np - c_min) / (c_max - c_min)
            else:
                cam_np = np.zeros_like(cam_np, dtype=np.float32)
            return cam_np.astype(np.float32), prob
        finally:
            self._remove_hooks()


def overlay_heatmap_bgr(
    face_bgr: np.ndarray,
    heatmap_01: np.ndarray,
    alpha: float = 0.45,
) -> np.ndarray:
    """Blend a [0,1] heatmap over a BGR image using JET colormap."""
    h, w = face_bgr.shape[:2]
    hm_resized = cv2.resize(heatmap_01, (w, h), interpolation=cv2.INTER_LINEAR)
    u8 = np.clip(hm_resized * 255.0, 0, 255).astype(np.uint8)
    colored = cv2.applyColorMap(u8, cv2.COLORMAP_JET)
    return cv2.addWeighted(face_bgr, 1.0 - alpha, colored, alpha, 0)


def encode_png_bytes(bgr_img: np.ndarray) -> bytes:
    """Encode a BGR image as PNG bytes."""
    ok, buf = cv2.imencode(".png", bgr_img)
    if not ok:
        raise RuntimeError("Failed to encode PNG image.")
    return buf.tobytes()

