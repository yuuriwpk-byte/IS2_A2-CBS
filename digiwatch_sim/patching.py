"""Input preparation, overlapping patch extraction, and arithmetic-mean stitching."""

from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np
from PIL import Image


def resize_direct_lanczos(image: Image.Image, size: int = 512) -> np.ndarray:
    """Convert to RGB and resize directly to (size, size) using Lanczos without padding."""
    rgb = image.convert("RGB")
    resized = rgb.resize((size, size), resample=Image.Resampling.LANCZOS)
    return np.asarray(resized, dtype=np.uint8)


def resize_mask_nearest(mask: np.ndarray, size: int = 512) -> np.ndarray:
    """Resize a 2D binary mask directly to (size, size) with nearest-neighbor interpolation."""
    pil_mask = Image.fromarray((mask > 0).astype(np.uint8) * 255, mode="L")
    resized = pil_mask.resize((size, size), resample=Image.Resampling.NEAREST)
    return np.asarray(resized, dtype=np.uint8) > 0


def compute_offsets(canvas_size: int = 512, patch_size: int = 256, stride: int = 64) -> List[int]:
    """Compute grid offsets ensuring exact coverage of [0, canvas_size]."""
    if canvas_size < patch_size:
        raise ValueError(f"canvas_size ({canvas_size}) must be >= patch_size ({patch_size}).")
    if stride <= 0:
        raise ValueError("stride must be positive.")
    if (canvas_size - patch_size) % stride != 0:
        raise ValueError(
            f"(canvas_size - patch_size) = {canvas_size - patch_size} must be divisible by stride = {stride}."
        )
    return list(range(0, canvas_size - patch_size + 1, stride))


def extract_patches(
    image_rgb: np.ndarray,
    patch_size: int = 256,
    stride: int = 64,
) -> Tuple[List[np.ndarray], List[Tuple[int, int]]]:
    """Extract overlapping square patches and their (y, x) top-left coordinates."""
    h, w, _ = image_rgb.shape
    ys = compute_offsets(h, patch_size, stride)
    xs = compute_offsets(w, patch_size, stride)
    patches: List[np.ndarray] = []
    coords: List[Tuple[int, int]] = []
    for y in ys:
        for x in xs:
            patches.append(image_rgb[y : y + patch_size, x : x + patch_size].copy())
            coords.append((y, x))
    return patches, coords


def stitch_patches_mean(
    patches: Sequence[np.ndarray],
    coords: Sequence[Tuple[int, int]],
    canvas_shape: Tuple[int, int] = (512, 512),
) -> np.ndarray:
    """Reconstruct RGB image using the exact arithmetic mean of overlapping pixels."""
    h, w = canvas_shape
    accum = np.zeros((h, w, 3), dtype=np.float64)
    counts = np.zeros((h, w, 1), dtype=np.float64)
    for patch, (y, x) in zip(patches, coords):
        ph, pw, _ = patch.shape
        accum[y : y + ph, x : x + pw] += patch.astype(np.float64)
        counts[y : y + ph, x : x + pw] += 1.0
    if np.any(counts == 0):
        raise ValueError("Some canvas pixels were not covered by any patch.")
    mean = accum / counts
    return np.clip(np.rint(mean), 0, 255).astype(np.uint8)
