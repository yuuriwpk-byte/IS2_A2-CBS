"""Classical A2-CBS underwater enhancement: DCP -> CLAHE -> WP (White Patch)."""

from __future__ import annotations

import cv2
import numpy as np


def _guided_filter(guide: np.ndarray, src: np.ndarray, radius: int = 15, eps: float = 1e-3) -> np.ndarray:
    """Fast grayscale guided filter using OpenCV boxFilter (no contrib needed)."""
    ksize = (2 * radius + 1, 2 * radius + 1)
    mean_i = cv2.boxFilter(guide, cv2.CV_64F, ksize)
    mean_p = cv2.boxFilter(src, cv2.CV_64F, ksize)
    corr_i = cv2.boxFilter(guide * guide, cv2.CV_64F, ksize)
    corr_ip = cv2.boxFilter(guide * src, cv2.CV_64F, ksize)
    var_i = corr_i - mean_i * mean_i
    cov_ip = corr_ip - mean_i * mean_p
    a = cov_ip / (var_i + eps)
    b = mean_p - a * mean_i
    mean_a = cv2.boxFilter(a, cv2.CV_64F, ksize)
    mean_b = cv2.boxFilter(b, cv2.CV_64F, ksize)
    return mean_a * guide + mean_b


def dcp_dehaze(
    rgb: np.ndarray,
    patch_size: int = 15,
    omega: float = 0.95,
    t0: float = 0.1,
    guided_radius: int = 15,
) -> np.ndarray:
    """Dark Channel Prior dehazing (He et al.) on an H x W x 3 uint8 RGB image."""
    img = rgb.astype(np.float64) / 255.0
    min_ch = np.min(img, axis=2)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (patch_size, patch_size))
    dark = cv2.erode(min_ch, kernel)

    # Atmospheric light: mean of top 0.1% brightest dark-channel pixels
    n_px = dark.size
    n_top = max(1, int(n_px * 0.001))
    flat_idx = np.argpartition(dark.ravel(), -n_top)[-n_top:]
    atmo = img.reshape(-1, 3)[flat_idx].mean(axis=0)
    atmo = np.maximum(atmo, 1e-4)

    norm_img = img / atmo[None, None, :]
    norm_dark = cv2.erode(np.min(norm_img, axis=2), kernel)
    t_est = 1.0 - omega * norm_dark

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float64) / 255.0
    t_ref = _guided_filter(gray, t_est, radius=guided_radius, eps=1e-3)
    t_ref = np.clip(t_ref, t0, 1.0)

    rec = (img - atmo[None, None, :]) / t_ref[:, :, None] + atmo[None, None, :]
    return np.clip(np.rint(rec * 255.0), 0, 255).astype(np.uint8)


def clahe_lab(rgb: np.ndarray, clip_limit: float = 2.0, tile_grid: int = 8) -> np.ndarray:
    """CLAHE on the L channel in CIELAB space to preserve hue."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_grid, tile_grid))
    l_eq = clahe.apply(l_ch)
    merged = cv2.merge([l_eq, a_ch, b_ch])
    return cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)


def white_patch(rgb: np.ndarray, percentile: float = 99.5) -> np.ndarray:
    """White Patch (Max-RGB / percentile) color constancy per channel."""
    img = rgb.astype(np.float64)
    scale = np.percentile(img.reshape(-1, 3), percentile, axis=0)
    scale = np.maximum(scale, 1.0)
    balanced = img * (255.0 / scale[None, None, :])
    return np.clip(np.rint(balanced), 0, 255).astype(np.uint8)


def enhance_dcp_clahe_wp(rgb: np.ndarray) -> np.ndarray:
    """Apply A2-CBS sequence: DCP -> CLAHE -> WP."""
    step1 = dcp_dehaze(rgb)
    step2 = clahe_lab(step1)
    step3 = white_patch(step2)
    return step3
