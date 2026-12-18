"""
common/enhancement.py - Underwater Image Enhancement System (DCP -> CLAHE -> WP99)
ระบบปรับปรุงคุณภาพภาพใต้น้ำตามลำดับ 3 ขั้นตอน: DCP -> CLAHE -> WP99
==================================================================================

Sequence (ลำดับการทำงาน):
  1. DCP   (Dark Channel Prior, He et al. 2009) - ลดหมอกและความขุ่นของน้ำ (dehazing)
  2. CLAHE (CIELAB L* channel)                  - เพิ่มความคมชัดเฉพาะส่วนโดยไม่เปลี่ยนเฉดสี
  3. WP99  (White Patch, 99th percentile)       - แก้สีเพี้ยนจากน้ำ (ฟ้า/เขียว) ด้วยเปอร์เซ็นไทล์ที่ 99

Conventions:
  * Internal processing uses H x W x 3 ``uint8`` RGB arrays.
  * Pass ``color_order="bgr"`` when calling directly with OpenCV BGR images.
  * Default parameters live in ``pipeline/params.yaml`` under ``enhancement:``.
  * Image file I/O uses ``np.fromfile`` + ``cv2.imdecode`` / ``cv2.imencode`` so
    Windows paths containing Thai/Unicode characters always work.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np

ColorOrder = Literal["rgb", "bgr"]
DEFAULT_ORDER: tuple[str, ...] = ("dcp", "clahe", "wp99")
STAGE_LABELS: dict[str, str] = {
    "original": "Original",
    "dcp": "1. DCP",
    "clahe": "2. CLAHE",
    "wp99": "3. WP99",
}


# =============================================================================
# Configuration & result containers
# =============================================================================
@dataclass(frozen=True)
class DCPConfig:
    patch_size: int = 15
    omega: float = 0.95
    t0: float = 0.10
    top_percent: float = 0.001
    guided_radius: int = 15
    guided_eps: float = 1e-3

    def __post_init__(self) -> None:
        if self.patch_size < 1:
            raise ValueError(f"dcp.patch_size must be >= 1, got {self.patch_size}")
        if not (0.0 <= self.omega <= 1.0):
            raise ValueError(f"dcp.omega must be in [0, 1], got {self.omega}")
        if not (0.0 < self.t0 <= 1.0):
            raise ValueError(f"dcp.t0 must be in (0, 1], got {self.t0}")
        if not (0.0 < self.top_percent <= 1.0):
            raise ValueError(f"dcp.top_percent must be in (0, 1], got {self.top_percent}")
        if self.guided_radius < 1:
            raise ValueError(f"dcp.guided_radius must be >= 1, got {self.guided_radius}")
        if self.guided_eps <= 0.0:
            raise ValueError(f"dcp.guided_eps must be > 0, got {self.guided_eps}")


@dataclass(frozen=True)
class CLAHEConfig:
    clip_limit: float = 2.0
    tile_grid: int = 8

    def __post_init__(self) -> None:
        if self.clip_limit <= 0.0:
            raise ValueError(f"clahe.clip_limit must be > 0, got {self.clip_limit}")
        if self.tile_grid < 1:
            raise ValueError(f"clahe.tile_grid must be >= 1, got {self.tile_grid}")


@dataclass(frozen=True)
class WP99Config:
    percentile: float = 99.0
    max_gain: float | None = None

    def __post_init__(self) -> None:
        if not (0.0 < self.percentile <= 100.0):
            raise ValueError(f"wp99.percentile must be in (0, 100], got {self.percentile}")
        if self.max_gain is not None and self.max_gain <= 0.0:
            raise ValueError(f"wp99.max_gain must be > 0, got {self.max_gain}")


@dataclass(frozen=True)
class EnhancementConfig:
    """Configuration for the 3-stage DCP -> CLAHE -> WP99 enhancement pipeline."""

    order: tuple[str, ...] = DEFAULT_ORDER
    dcp: DCPConfig = field(default_factory=DCPConfig)
    clahe: CLAHEConfig = field(default_factory=CLAHEConfig)
    wp99: WP99Config = field(default_factory=WP99Config)

    def __post_init__(self) -> None:
        normalized = tuple(str(s).strip().lower() for s in self.order)
        if not normalized:
            raise ValueError("enhancement.order must contain at least one stage")
        valid = {"dcp", "clahe", "wp99"}
        unknown = [s for s in normalized if s not in valid]
        if unknown:
            raise ValueError(f"unknown enhancement stage(s): {unknown}. Valid: {sorted(valid)}")
        object.__setattr__(self, "order", normalized)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> EnhancementConfig:
        raw = data or {}
        dcp_raw = raw.get("dcp") or {}
        clahe_raw = raw.get("clahe") or {}
        wp_raw = raw.get("wp99") or {}
        order = tuple(raw.get("order") or DEFAULT_ORDER)
        return cls(
            order=order,
            dcp=DCPConfig(
                patch_size=int(dcp_raw.get("patch_size", 15)),
                omega=float(dcp_raw.get("omega", 0.95)),
                t0=float(dcp_raw.get("t0", 0.10)),
                top_percent=float(dcp_raw.get("top_percent", 0.001)),
                guided_radius=int(dcp_raw.get("guided_radius", 15)),
                guided_eps=float(dcp_raw.get("guided_eps", 1e-3)),
            ),
            clahe=CLAHEConfig(
                clip_limit=float(clahe_raw.get("clip_limit", 2.0)),
                tile_grid=int(clahe_raw.get("tile_grid", 8)),
            ),
            wp99=WP99Config(
                percentile=float(wp_raw.get("percentile", 99.0)),
                max_gain=None if wp_raw.get("max_gain") is None else float(wp_raw["max_gain"]),
            ),
        )

    @classmethod
    def from_params(cls, params: Any) -> EnhancementConfig:
        """Build from a ``Params`` object loaded via ``common.config.load_params``."""
        section = params.section("enhancement") if hasattr(params, "section") else (params or {}).get("enhancement", {})
        return cls.from_dict(section)

    def to_dict(self) -> dict[str, Any]:
        return {
            "order": list(self.order),
            "dcp": {
                "patch_size": self.dcp.patch_size,
                "omega": self.dcp.omega,
                "t0": self.dcp.t0,
                "top_percent": self.dcp.top_percent,
                "guided_radius": self.dcp.guided_radius,
                "guided_eps": self.dcp.guided_eps,
            },
            "clahe": {
                "clip_limit": self.clahe.clip_limit,
                "tile_grid": self.clahe.tile_grid,
            },
            "wp99": {
                "percentile": self.wp99.percentile,
                "max_gain": self.wp99.max_gain,
            },
        }


@dataclass
class EnhancementResult:
    """Outputs and diagnostics from a single run of ``EnhancementSystem``."""

    output: np.ndarray
    color_order: ColorOrder
    stages: dict[str, np.ndarray]        # "original", "dcp", "clahe", "wp99" in requested color_order
    diagnostics: dict[str, Any]          # atmospheric light, WP99 gains, timings, etc.
    duration_ms: float
    maps: dict[str, np.ndarray] = field(default_factory=dict)  # optional grayscale maps (dark, transmission)


# =============================================================================
# Validation & Unicode-safe image I/O
# =============================================================================
def _validate_uint8_image(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"expected H x W x 3 image, got shape {arr.shape}")
    if arr.dtype != np.uint8:
        raise ValueError(f"expected uint8 image, got dtype {arr.dtype}")
    if arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError(f"image must be non-empty, got shape {arr.shape}")
    return arr


def _convert_order(image: np.ndarray, src: ColorOrder, dst: ColorOrder) -> np.ndarray:
    if src == dst:
        return image
    if src == "bgr" and dst == "rgb":
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    if src == "rgb" and dst == "bgr":
        return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    raise ValueError(f"unsupported color_order conversion: {src!r} -> {dst!r}")


def read_image_rgb(path: str | Path) -> np.ndarray:
    """Read an image file into uint8 RGB (supports Unicode paths on Windows)."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"image not found: {p}")
    buf = np.fromfile(str(p), dtype=np.uint8)
    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"failed to decode image: {p}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def write_image_rgb(path: str | Path, image_rgb: np.ndarray, jpeg_quality: int = 95) -> Path:
    """Write a uint8 RGB image to disk (supports Unicode paths on Windows)."""
    rgb = _validate_uint8_image(image_rgb)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    ext = p.suffix.lower() or ".png"
    encode_params: list[int] = []
    if ext in (".jpg", ".jpeg"):
        encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), int(np.clip(jpeg_quality, 1, 100))]
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok, encoded = cv2.imencode(ext, bgr, encode_params)
    if not ok:
        raise ValueError(f"failed to encode image with extension {ext!r}: {p}")
    encoded.tofile(str(p))
    return p


def write_image_gray(path: str | Path, image_gray: np.ndarray) -> Path:
    """Write a 2D uint8 grayscale map to disk (supports Unicode paths on Windows)."""
    arr = np.asarray(image_gray)
    if arr.ndim != 2 or arr.dtype != np.uint8:
        raise ValueError(f"expected H x W uint8 grayscale image, got shape={arr.shape}, dtype={arr.dtype}")
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    ext = p.suffix.lower() or ".png"
    ok, encoded = cv2.imencode(ext, arr)
    if not ok:
        raise ValueError(f"failed to encode grayscale image: {p}")
    encoded.tofile(str(p))
    return p


# =============================================================================
# Stage 1: DCP (Dark Channel Prior)
# =============================================================================
def _guided_filter(guide: np.ndarray, src: np.ndarray, radius: int = 15, eps: float = 1e-3) -> np.ndarray:
    """Fast grayscale guided filter via OpenCV boxFilter (no opencv-contrib required)."""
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
    t0: float = 0.10,
    top_percent: float = 0.001,
    guided_radius: int = 15,
    guided_eps: float = 1e-3,
    return_info: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
    """Step 1: Dark Channel Prior dehazing (He et al., 2009) on a uint8 RGB image."""
    rgb = _validate_uint8_image(rgb)
    img = rgb.astype(np.float64) / 255.0

    # 1. Dark channel across RGB inside a local rectangular patch
    min_ch = np.min(img, axis=2)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (patch_size, patch_size))
    dark = cv2.erode(min_ch, kernel)

    # 2. Atmospheric light: mean of the brightest `top_percent` dark-channel pixels
    n_top = max(1, int(dark.size * top_percent))
    flat_idx = np.argpartition(dark.ravel(), -n_top)[-n_top:]
    atmo = img.reshape(-1, 3)[flat_idx].mean(axis=0)
    atmo = np.maximum(atmo, 1e-4)

    # 3. Initial transmission map + guided-filter refinement
    norm_dark = cv2.erode(np.min(img / atmo[None, None, :], axis=2), kernel)
    t_est = 1.0 - omega * norm_dark
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float64) / 255.0
    t_ref = _guided_filter(gray, t_est, radius=guided_radius, eps=guided_eps)
    t_ref = np.clip(t_ref, t0, 1.0)

    # 4. Recover scene radiance
    rec = (img - atmo[None, None, :]) / t_ref[:, :, None] + atmo[None, None, :]
    out = np.clip(np.rint(rec * 255.0), 0, 255).astype(np.uint8)

    if not return_info:
        return out
    info = {
        "atmospheric_light_rgb": [round(float(v), 5) for v in atmo],
        "transmission_mean": round(float(t_ref.mean()), 5),
        "transmission_min": round(float(t_ref.min()), 5),
        "dark_channel_u8": np.clip(np.rint(dark * 255.0), 0, 255).astype(np.uint8),
        "transmission_u8": np.clip(np.rint(t_ref * 255.0), 0, 255).astype(np.uint8),
    }
    return out, info


# =============================================================================
# Stage 2: CLAHE (CIELAB L* channel)
# =============================================================================
def clahe_lab(
    rgb: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid: int = 8,
    return_info: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
    """Step 2: CLAHE on the L* channel in CIELAB space to preserve hue."""
    rgb = _validate_uint8_image(rgb)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_grid, tile_grid))
    l_eq = clahe.apply(l_ch)
    out = cv2.cvtColor(cv2.merge([l_eq, a_ch, b_ch]), cv2.COLOR_LAB2RGB)

    if not return_info:
        return out
    info = {
        "l_mean_before": round(float(l_ch.mean()), 2),
        "l_mean_after": round(float(l_eq.mean()), 2),
        "l_std_before": round(float(l_ch.std()), 2),
        "l_std_after": round(float(l_eq.std()), 2),
    }
    return out, info


# =============================================================================
# Stage 3: WP99 (Robust White Patch at 99th percentile)
# =============================================================================
def white_patch_99(
    rgb: np.ndarray,
    percentile: float = 99.0,
    max_gain: float | None = None,
    return_info: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
    """Step 3: White Patch (99th percentile / WP99) per-channel color constancy."""
    rgb = _validate_uint8_image(rgb)
    img = rgb.astype(np.float64)
    white_pt = np.percentile(img.reshape(-1, 3), percentile, axis=0)
    scale = np.maximum(white_pt, 1.0)
    gains = 255.0 / scale
    if max_gain is not None:
        gains = np.minimum(gains, max_gain)
    balanced = img * gains[None, None, :]
    out = np.clip(np.rint(balanced), 0, 255).astype(np.uint8)

    if not return_info:
        return out
    info = {
        "percentile": float(percentile),
        "white_point_rgb": [round(float(v), 2) for v in white_pt],
        "gains_rgb": [round(float(v), 4) for v in gains],
    }
    return out, info


# =============================================================================
# Comparison helper
# =============================================================================
def make_comparison_strip(
    stages_rgb: dict[str, np.ndarray],
    order: tuple[str, ...] = DEFAULT_ORDER,
    max_panel_width: int = 640,
) -> np.ndarray:
    """Build a horizontal comparison image: Original | 1. DCP | 2. CLAHE | 3. WP99."""
    keys = ["original", *[k for k in order if k in stages_rgb]]
    panels: list[np.ndarray] = []
    header_h = 36

    for idx, key in enumerate(keys):
        img = stages_rgb[key]
        h, w = img.shape[:2]
        if max_panel_width and w > max_panel_width:
            new_h = max(1, int(round(h * (max_panel_width / w))))
            img = cv2.resize(img, (max_panel_width, new_h), interpolation=cv2.INTER_AREA)
            h, w = img.shape[:2]
        banner = np.full((header_h, w, 3), (24, 28, 34), dtype=np.uint8)
        label = "Original" if key == "original" else f"{idx}. {key.upper()}"
        cv2.putText(
            banner,
            label,
            (12, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (240, 244, 248),
            2,
            cv2.LINE_AA,
        )
        panels.append(np.vstack([banner, img]))

    sep = np.full((panels[0].shape[0], 4, 3), (255, 255, 255), dtype=np.uint8)
    combined: list[np.ndarray] = []
    for i, panel in enumerate(panels):
        if i > 0:
            combined.append(sep)
        combined.append(panel)
    return np.hstack(combined)


# =============================================================================
# Orchestrator: EnhancementSystem (DCP -> CLAHE -> WP99)
# =============================================================================
class EnhancementSystem:
    """End-to-end 3-stage underwater image enhancement system: DCP -> CLAHE -> WP99."""

    def __init__(self, config: EnhancementConfig | None = None) -> None:
        self.config = config or EnhancementConfig()

    @classmethod
    def from_params(cls, params: Any) -> EnhancementSystem:
        return cls(EnhancementConfig.from_params(params))

    def _run_stage(self, name: str, rgb: np.ndarray, collect_info: bool) -> tuple[np.ndarray, dict[str, Any]]:
        if name == "dcp":
            c = self.config.dcp
            res = dcp_dehaze(
                rgb,
                patch_size=c.patch_size,
                omega=c.omega,
                t0=c.t0,
                top_percent=c.top_percent,
                guided_radius=c.guided_radius,
                guided_eps=c.guided_eps,
                return_info=collect_info,
            )
        elif name == "clahe":
            c = self.config.clahe
            res = clahe_lab(rgb, clip_limit=c.clip_limit, tile_grid=c.tile_grid, return_info=collect_info)
        elif name == "wp99":
            c = self.config.wp99
            res = white_patch_99(rgb, percentile=c.percentile, max_gain=c.max_gain, return_info=collect_info)
        else:
            raise ValueError(f"unknown enhancement stage: {name!r}")

        if collect_info:
            return res  # type: ignore[return-value]
        return res, {}  # type: ignore[return-value]

    def enhance(
        self,
        image: np.ndarray,
        color_order: ColorOrder = "rgb",
        return_details: bool = False,
    ) -> np.ndarray | EnhancementResult:
        """Apply DCP -> CLAHE -> WP99 to a uint8 H x W x 3 image.

        Parameters
        ----------
        image : uint8 numpy array (H, W, 3) in ``color_order``.
        color_order : ``"rgb"`` (default) or ``"bgr"`` (OpenCV default).
        return_details : if True, return ``EnhancementResult`` with every stage
            and diagnostic metadata; otherwise return only the final array.
        """
        arr = _validate_uint8_image(image)
        if color_order not in ("rgb", "bgr"):
            raise ValueError(f"color_order must be 'rgb' or 'bgr', got {color_order!r}")

        rgb = _convert_order(arr, color_order, "rgb")
        t_start = time.perf_counter()

        if not return_details:
            cur = rgb
            for stage in self.config.order:
                cur, _ = self._run_stage(stage, cur, collect_info=False)
            return _convert_order(cur, "rgb", color_order)

        stages_rgb: dict[str, np.ndarray] = {"original": rgb}
        diagnostics: dict[str, Any] = {"order": list(self.config.order), "stages": {}}
        maps: dict[str, np.ndarray] = {}

        cur = rgb
        for stage in self.config.order:
            t0 = time.perf_counter()
            cur, info = self._run_stage(stage, cur, collect_info=True)
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            if stage == "dcp":
                maps["dark_channel"] = info.pop("dark_channel_u8")
                maps["transmission"] = info.pop("transmission_u8")
            info["duration_ms"] = elapsed_ms
            diagnostics["stages"][stage] = info
            stages_rgb[stage] = cur

        total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        stages_out = {k: _convert_order(v, "rgb", color_order) for k, v in stages_rgb.items()}
        final_out = stages_out[self.config.order[-1]]
        return EnhancementResult(
            output=final_out,
            color_order=color_order,
            stages=stages_out,
            diagnostics=diagnostics,
            duration_ms=total_ms,
            maps=maps,
        )

    def enhance_file(
        self,
        input_path: str | Path,
        output_path: str | Path,
        save_stages_dir: str | Path | None = None,
        save_maps: bool = False,
        save_comparison_path: str | Path | None = None,
        jpeg_quality: int = 95,
        comparison_max_width: int = 640,
    ) -> dict[str, Any]:
        """Read, enhance, and write one image file, optionally saving stages and comparison."""
        src = Path(input_path)
        dst = Path(output_path)
        rgb = read_image_rgb(src)
        need_details = bool(save_stages_dir or save_maps or save_comparison_path)
        result = self.enhance(rgb, color_order="rgb", return_details=True)
        assert isinstance(result, EnhancementResult)

        write_image_rgb(dst, result.output, jpeg_quality=jpeg_quality)

        saved_stages: dict[str, str] = {}
        if save_stages_dir is not None:
            sdir = Path(save_stages_dir)
            stem = src.stem
            for idx, stage in enumerate(self.config.order, start=1):
                sp = sdir / f"{stem}_{idx}_{stage}.png"
                write_image_rgb(sp, result.stages[stage], jpeg_quality=jpeg_quality)
                saved_stages[stage] = str(sp)

        saved_maps: dict[str, str] = {}
        if save_maps and result.maps:
            mdir = Path(save_stages_dir) if save_stages_dir is not None else dst.parent / "maps"
            stem = src.stem
            for mname, marr in result.maps.items():
                mp = mdir / f"{stem}_{mname}.png"
                write_image_gray(mp, marr)
                saved_maps[mname] = str(mp)

        comparison_saved: str | None = None
        if save_comparison_path is not None and need_details:
            strip = make_comparison_strip(
                result.stages,
                order=self.config.order,
                max_panel_width=comparison_max_width,
            )
            write_image_rgb(save_comparison_path, strip, jpeg_quality=jpeg_quality)
            comparison_saved = str(save_comparison_path)

        h, w = rgb.shape[:2]
        return {
            "input": str(src),
            "output": str(dst),
            "width": w,
            "height": h,
            "duration_ms": result.duration_ms,
            "diagnostics": result.diagnostics,
            "stages": saved_stages,
            "maps": saved_maps,
            "comparison": comparison_saved,
        }


# =============================================================================
# Convenience top-level function
# =============================================================================
def enhance_dcp_clahe_wp99(
    image: np.ndarray,
    config: EnhancementConfig | None = None,
    color_order: ColorOrder = "rgb",
) -> np.ndarray:
    """Apply the default DCP -> CLAHE -> WP99 sequence and return the enhanced image."""
    out = EnhancementSystem(config).enhance(image, color_order=color_order, return_details=False)
    assert isinstance(out, np.ndarray)
    return out
