"""Frequency-domain (2D FFT & 2D DCT) feature extraction and visualization.

AI generators (GANs / Diffusion models) often leave subtle upsampling grid artifacts,
spectral roll-off differences, or unnatural high-frequency energy distributions that
are easier to spot in the frequency domain than in raw RGB pixels.
"""

from __future__ import annotations

import cv2
import numpy as np


def compute_fft_magnitude(gray_or_bgr: np.ndarray, size: int = 256) -> np.ndarray:
    """Compute centered 2D FFT log-magnitude spectrum normalized to [0, 1]."""
    if gray_or_bgr.ndim == 3:
        gray = cv2.cvtColor(gray_or_bgr, cv2.COLOR_BGR2GRAY)
    else:
        gray = gray_or_bgr
    gray = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    # Subtract mean to suppress huge DC spike at the center
    gray = gray - np.mean(gray)
    f = np.fft.fft2(gray)
    fshift = np.fft.fftshift(f)
    mag = np.log1p(np.abs(fshift))
    m_min, m_max = float(mag.min()), float(mag.max())
    if m_max - m_min < 1e-8:
        return np.zeros_like(mag, dtype=np.float32)
    return ((mag - m_min) / (m_max - m_min)).astype(np.float32)


def compute_radial_fft_profile(gray_or_bgr: np.ndarray, num_bins: int = 32, size: int = 256) -> np.ndarray:
    """Compute azimuthally averaged radial 1D power profile (length = num_bins)."""
    mag = compute_fft_magnitude(gray_or_bgr, size=size)
    h, w = mag.shape
    cy, cx = h // 2, w // 2
    y, x = np.ogrid[:h, :w]
    r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
    max_r = np.sqrt(cx**2 + cy**2)
    bin_idx = np.clip((r / max_r * num_bins).astype(np.int32), 0, num_bins - 1)
    sums = np.bincount(bin_idx.ravel(), weights=mag.ravel(), minlength=num_bins)
    counts = np.bincount(bin_idx.ravel(), minlength=num_bins).clip(min=1)
    return (sums / counts).astype(np.float32)


def compute_dct_band_features(gray_or_bgr: np.ndarray, num_bands: int = 16, size: int = 256) -> np.ndarray:
    """Compute log-energy across radial frequency bands of the 2D DCT."""
    if gray_or_bgr.ndim == 3:
        gray = cv2.cvtColor(gray_or_bgr, cv2.COLOR_BGR2GRAY)
    else:
        gray = gray_or_bgr
    gray = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    dct_coeff = cv2.dct(gray)
    log_abs = np.log1p(np.abs(dct_coeff))

    y, x = np.ogrid[:size, :size]
    dist = np.sqrt(x**2 + y**2)
    max_d = np.sqrt(2.0) * size
    band_idx = np.clip((dist / max_d * num_bands).astype(np.int32), 0, num_bands - 1)
    sums = np.bincount(band_idx.ravel(), weights=log_abs.ravel(), minlength=num_bands)
    counts = np.bincount(band_idx.ravel(), minlength=num_bands).clip(min=1)
    profile = (sums / counts).astype(np.float32)
    norm = np.linalg.norm(profile) + 1e-8
    return (profile / norm).astype(np.float32)


def extract_frequency_feature_vector(gray_or_bgr: np.ndarray) -> np.ndarray:
    """Return a 50-dim frequency feature vector (32 radial FFT + 16 DCT bands + 2 ratios)."""
    fft_prof = compute_radial_fft_profile(gray_or_bgr, num_bins=32)
    dct_prof = compute_dct_band_features(gray_or_bgr, num_bands=16)

    low_energy = float(np.mean(fft_prof[:8]))
    mid_energy = float(np.mean(fft_prof[8:20]))
    high_energy = float(np.mean(fft_prof[20:]))
    high_low_ratio = high_energy / (low_energy + 1e-6)
    high_mid_ratio = high_energy / (mid_energy + 1e-6)

    return np.concatenate(
        [fft_prof, dct_prof, np.array([high_low_ratio, high_mid_ratio], dtype=np.float32)]
    ).astype(np.float32)


def render_fft_heatmap_png(gray_or_bgr: np.ndarray, size: int = 256) -> bytes:
    """Render a color-mapped 2D FFT log-magnitude spectrum as PNG bytes for the UI."""
    mag = compute_fft_magnitude(gray_or_bgr, size=size)
    u8 = np.clip(mag * 255.0, 0, 255).astype(np.uint8)
    colored = cv2.applyColorMap(u8, cv2.COLORMAP_INFERNO)
    ok, buf = cv2.imencode(".png", colored)
    if not ok:
        raise RuntimeError("Failed to encode FFT spectrum PNG.")
    return buf.tobytes()

