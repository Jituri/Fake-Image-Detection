"""Attention Rollout visual explanation for Vision Transformer (ViT) detectors."""

from __future__ import annotations

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ViTAttentionRollout:
    """Computes Attention Rollout maps across all blocks of a timm ViT model."""

    def __init__(self, vit_detector: nn.Module, discard_ratio: float = 0.1) -> None:
        self.model = vit_detector
        self.discard_ratio = discard_ratio
        self._attentions: list[torch.Tensor] = []

    @torch.no_grad()
    def generate(
        self,
        input_tensor: torch.Tensor,
        freq_tensor: torch.Tensor | None = None,
    ) -> tuple[np.ndarray, float]:
        """Return (attention_map_01 [H, W], predicted_fake_prob)."""
        self.model.eval()
        self._attentions.clear()

        backbone = getattr(self.model, "backbone", self.model)
        blocks = getattr(backbone, "blocks", None)
        if blocks is None:
            raise ValueError("Model does not expose ViT transformer blocks.")

        handles = []
        orig_fused = []
        try:
            for blk in blocks:
                orig_fused.append(getattr(blk.attn, "fused_attn", False))
                if hasattr(blk.attn, "fused_attn"):
                    blk.attn.fused_attn = False

                def _hook(_mod, inp, _out):
                    # attn_drop receives [B, heads, N, N] post-softmax attention matrix
                    self._attentions.append(inp[0].detach().cpu())

                handles.append(blk.attn.attn_drop.register_forward_hook(_hook))

            logit = self.model(input_tensor, freq_tensor) if freq_tensor is not None else self.model(input_tensor)
            prob = float(torch.sigmoid(logit).item())
        finally:
            for h in handles:
                h.remove()
            for blk, flag in zip(blocks, orig_fused):
                if hasattr(blk.attn, "fused_attn"):
                    blk.attn.fused_attn = flag

        if not self._attentions:
            raise RuntimeError("Attention Rollout captured zero attention maps.")

        num_tokens = self._attentions[0].shape[-1]
        result = torch.eye(num_tokens)

        for attn in self._attentions:
            # attn shape: [1, heads, N, N] -> mean over heads
            attn_heads_fused = attn[0].mean(dim=0)
            if self.discard_ratio > 0.0:
                flat = attn_heads_fused.view(-1)
                k = int(flat.numel() * self.discard_ratio)
                if k > 0:
                    _, idx = flat.topk(k, largest=False)
                    flat_clone = flat.clone()
                    flat_clone[idx] = 0.0
                    attn_heads_fused = flat_clone.view_as(attn_heads_fused)

            a = attn_heads_fused + torch.eye(num_tokens)
            a = a / a.sum(dim=-1, keepdim=True).clamp(min=1e-8)
            result = torch.matmul(a, result)

        # Row 0 is [CLS] token attention to patch tokens 1..N-1
        mask = result[0, 1:]
        grid_size = int(math.sqrt(mask.numel()))
        if grid_size * grid_size != mask.numel():
            raise RuntimeError(f"Expected square patch grid, got {mask.numel()} tokens.")

        mask = mask.reshape(1, 1, grid_size, grid_size)
        mask = F.interpolate(
            mask,
            size=(input_tensor.shape[2], input_tensor.shape[3]),
            mode="bilinear",
            align_corners=False,
        )
        mask_np = mask.squeeze().numpy()
        m_min, m_max = float(mask_np.min()), float(mask_np.max())
        if m_max - m_min > 1e-8:
            mask_np = (mask_np - m_min) / (m_max - m_min)
        else:
            mask_np = np.zeros_like(mask_np, dtype=np.float32)
        return mask_np.astype(np.float32), prob

