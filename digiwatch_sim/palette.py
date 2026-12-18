"""Digital CoralWatch palette, two-stage RGB Euclidean matcher (Eq. 5-8), and visualization."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Sequence, Tuple

import numpy as np
from PIL import Image

# Exact 24-color digital CoralWatch RGB palette from MahmoudElMezain/DigiWatch (Color Matcher.py)
CORALWATCH_PALETTE: Dict[str, Tuple[int, int, int]] = {
    "B1": (247, 248, 232), "B2": (244, 247, 190), "B3": (235, 241, 133),
    "B4": (202, 208, 58),  "B5": (153, 159, 25),  "B6": (101, 121, 0),
    "C1": (246, 236, 234), "C2": (243, 203, 193), "C3": (235, 158, 138),
    "C4": (201, 97, 68),   "C5": (153, 61, 36),   "C6": (116, 21, 1),
    "D1": (246, 236, 224), "D2": (244, 220, 192), "D3": (235, 189, 137),
    "D4": (207, 150, 83),  "D5": (151, 94, 27),   "D6": (115, 59, 0),
    "E1": (245, 242, 225), "E2": (245, 233, 191), "E3": (237, 214, 136),
    "E4": (207, 175, 72),  "E5": (156, 128, 31),  "E6": (116, 89, 0),
}

SERIES = ("B", "C", "D", "E")
_LABELS = tuple(CORALWATCH_PALETTE.keys())
_REFERENCE_RGB = np.asarray(list(CORALWATCH_PALETTE.values()), dtype=np.float32)


@dataclass
class MatchResult:
    dominant_series: str
    dominant_scores_3_to_6: Dict[str, int]
    all_pale_tie: bool
    bleaching_pct: float
    binary_label: str
    a2cbs_grade: int
    foreground_pixels: int
    bleached_pixels: int
    grade_counts: Dict[str, int]
    grade_map: np.ndarray  # H x W uint8; 0 = background, 1..6 = CoralWatch shade


def map_a2cbs_grade(bleaching_pct: float) -> int:
    """Map bleaching percentage to the A2-CBS Grade 0-4 scale."""
    if bleaching_pct < 1.0:
        return 0
    if bleaching_pct <= 10.0:
        return 1
    if bleaching_pct <= 50.0:
        return 2
    if bleaching_pct <= 90.0:
        return 3
    return 4


def _nearest_l2(pixels: np.ndarray, refs: np.ndarray, chunk_size: int = 65536) -> np.ndarray:
    count = len(pixels)
    out = np.empty(count, dtype=np.uint8)
    for start in range(0, count, chunk_size):
        end = min(start + chunk_size, count)
        diff = pixels[start:end, None, :].astype(np.float32) - refs[None, :, :]
        dist_sq = np.sum(diff * diff, axis=2)
        out[start:end] = np.argmin(dist_sq, axis=1).astype(np.uint8)
    return out


def match_coralwatch(
    rgb: np.ndarray,
    mask: np.ndarray,
    bleached_grades: Sequence[int] = (1, 2, 3),
    bleaching_threshold: float = 50.0,
    chunk_size: int = 65536,
) -> MatchResult:
    """Run DigiWatch two-stage RGB Euclidean CoralWatch matching (1x1 pixel sampling)."""
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("rgb must be an H x W x 3 uint8 array.")
    if mask.ndim != 2 or mask.shape != rgb.shape[:2]:
        raise ValueError("mask must be a 2D boolean/binary array matching rgb shape.")

    fg = mask > 0
    fg_count = int(fg.sum())
    if fg_count == 0:
        raise ValueError("Foreground coral mask is empty.")

    pixels = rgb[fg]

    # Stage 1 (Eq. 5): nearest of all 24 CoralWatch colors
    initial = _nearest_l2(pixels, _REFERENCE_RGB, chunk_size=chunk_size)

    # Stage 2 (Eq. 6): majority vote on shades 3..6 for representative color group
    first_counts = np.bincount(initial, minlength=24).reshape(4, 6)
    scores = first_counts[:, 2:6].sum(axis=1)
    dominant_idx = int(np.argmax(scores))
    dominant_series = SERIES[dominant_idx]
    all_pale_tie = bool(scores.sum() == 0)

    # Stage 3 (Eq. 7): group-restricted final shade assignment (1..6)
    selected_refs = _REFERENCE_RGB[dominant_idx * 6 : (dominant_idx + 1) * 6]
    grades = _nearest_l2(pixels, selected_refs, chunk_size=chunk_size) + 1

    grade_counts_arr = np.bincount(grades, minlength=7)[1:7]
    bleached_set = {int(g) for g in bleached_grades}
    bleached_count = int(sum(grade_counts_arr[g - 1] for g in bleached_set))
    bleaching_pct = 100.0 * bleached_count / fg_count
    binary_label = "bleached" if bleaching_pct > bleaching_threshold else "healthy"

    grade_map = np.zeros(rgb.shape[:2], dtype=np.uint8)
    grade_map[fg] = grades

    return MatchResult(
        dominant_series=dominant_series,
        dominant_scores_3_to_6={SERIES[i]: int(scores[i]) for i in range(4)},
        all_pale_tie=all_pale_tie,
        bleaching_pct=bleaching_pct,
        binary_label=binary_label,
        a2cbs_grade=map_a2cbs_grade(bleaching_pct),
        foreground_pixels=fg_count,
        bleached_pixels=bleached_count,
        grade_counts={str(g): int(grade_counts_arr[g - 1]) for g in range(1, 7)},
        grade_map=grade_map,
    )


def render_matched_overlay(rgb: np.ndarray, result: MatchResult) -> np.ndarray:
    """Replace masked coral pixels with their matched digital CoralWatch RGB colors."""
    out = rgb.copy()
    lut = np.zeros((7, 3), dtype=np.uint8)
    for g in range(1, 7):
        lut[g] = CORALWATCH_PALETTE[f"{result.dominant_series}{g}"]
    fg = result.grade_map > 0
    out[fg] = lut[result.grade_map[fg]]
    return out


def render_mask_overlay(rgb: np.ndarray, mask: np.ndarray, color=(0, 255, 255), alpha: float = 0.35) -> np.ndarray:
    """Tint the segmented coral mask onto the RGB image."""
    out = rgb.astype(np.float32).copy()
    fg = mask > 0
    tint = np.asarray(color, dtype=np.float32)
    out[fg] = (1.0 - alpha) * out[fg] + alpha * tint
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def save_comparison_figure(
    original_512: np.ndarray,
    enhanced_512: np.ndarray,
    mask_512: np.ndarray,
    result: MatchResult,
    output_path: Path,
    title_suffix: str = "",
) -> None:
    """Save a 4-panel visual comparison plus CoralWatch shade distribution bar chart."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    mask_vis = render_mask_overlay(enhanced_512, mask_512)
    matched_vis = render_matched_overlay(enhanced_512, result)

    fig = plt.figure(figsize=(14, 7), constrained_layout=True)
    gs = fig.add_gridspec(2, 4, height_ratios=[3.2, 1.3])

    h, w = original_512.shape[:2]
    panels = [
        (f"1. Input ({w}×{h} RGB)", original_512),
        (f"2. Enhanced {title_suffix}".strip(), enhanced_512),
        ("3. Coral Mask Overlay", mask_vis),
        (f"4. CoralWatch ({result.dominant_series}) Match", matched_vis),
    ]
    for idx, (label, img) in enumerate(panels):
        ax = fig.add_subplot(gs[0, idx])
        ax.imshow(img)
        ax.set_title(label, fontsize=10, fontweight="bold")
        ax.axis("off")

    ax_bar = fig.add_subplot(gs[1, :3])
    shades = [f"{result.dominant_series}{g}" for g in range(1, 7)]
    counts = [result.grade_counts[str(g)] for g in range(1, 7)]
    pcts = [100.0 * c / result.foreground_pixels for c in counts]
    colors = [tuple(v / 255.0 for v in CORALWATCH_PALETTE[s]) for s in shades]
    edgecolors = ["#d62728" if g in (1, 2, 3) else "#2ca02c" for g in range(1, 7)]
    bars = ax_bar.bar(shades, pcts, color=colors, edgecolor=edgecolors, linewidth=2.0)
    for bar, pct in zip(bars, pcts):
        ax_bar.text(bar.get_x() + bar.get_width() / 2, pct + 1.0, f"{pct:.1f}%", ha="center", va="bottom", fontsize=9)
    ax_bar.set_ylim(0, max(100.0, max(pcts) + 12.0))
    ax_bar.set_ylabel("% of coral pixels")
    ax_bar.set_title("Shade Distribution (red border = bleached shades 1–3, green = healthy 4–6)", fontsize=9.5)
    ax_bar.grid(axis="y", linestyle="--", alpha=0.4)

    ax_info = fig.add_subplot(gs[1, 3])
    ax_info.axis("off")
    status_color = "#c62828" if result.binary_label == "bleached" else "#2e7d32"
    summary = (
        f"Status: {result.binary_label.upper()}\n"
        f"Bleaching: {result.bleaching_pct:.2f}%\n"
        f"A2-CBS Grade: {result.a2cbs_grade}\n"
        f"Series: {result.dominant_series}\n"
        f"Pixels: {result.bleached_pixels:,} / {result.foreground_pixels:,}\n"
        f"Votes (3–6): " + " ".join(f"{k}:{v}" for k, v in result.dominant_scores_3_to_6.items())
    )
    ax_info.text(
        0.05, 0.5, summary,
        va="center", ha="left", fontsize=9.5, family="monospace",
        bbox=dict(boxstyle="round,pad=0.6", facecolor="#f5f5f5", edgecolor=status_color, linewidth=2.0),
    )

    fig.savefig(output_path, dpi=150)
    plt.close(fig)
