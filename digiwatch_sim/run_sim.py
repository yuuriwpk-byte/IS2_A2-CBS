"""DigiWatch CLI Simulator — Winning Model (CLIP-UIE + 2x2 overlapping patches, stride 64)."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import numpy as np
from PIL import Image

from digiwatch_sim.dehazer import CLIPUIEDehazer, DEFAULT_WEIGHTS_PATH
from digiwatch_sim.enhance import enhance_dcp_clahe_wp
from digiwatch_sim.masking import (
    DEFAULT_YOLO_WEIGHTS,
    MaskItem,
    YOLOMaskProvider,
    bbox_to_mask,
    load_binary_mask,
    parse_bbox_str,
)
from digiwatch_sim.palette import (
    match_coralwatch,
    render_matched_overlay,
    save_comparison_figure,
)
from digiwatch_sim.patching import (
    extract_patches,
    resize_direct_lanczos,
    resize_mask_nearest,
    stitch_patches_mean,
)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def collect_images(input_path: Path) -> List[Path]:
    if input_path.is_file():
        return [input_path]
    if input_path.is_dir():
        return sorted(p for p in input_path.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    raise FileNotFoundError(f"Input path does not exist: {input_path}")


def resolve_masks(
    img_path: Path,
    orig_rgb: np.ndarray,
    canvas_rgb: np.ndarray,
    args: argparse.Namespace,
    yolo_provider: Optional[YOLOMaskProvider],
) -> List[MaskItem]:
    canvas_hw = canvas_rgb.shape[:2]
    if args.mask is not None:
        mpath = Path(args.mask)
        if mpath.is_dir():
            cand = mpath / f"{img_path.stem}.png"
            if not cand.exists():
                raise FileNotFoundError(f"Mask file not found for {img_path.name}: {cand}")
            mpath = cand
        mask_orig = load_binary_mask(mpath, orig_rgb.shape[:2])
        mask_512 = resize_mask_nearest(mask_orig, args.canvas_size)
        return [MaskItem(name="mask", mask=mask_512, meta={"mask_source": str(mpath)})]

    if args.mask_mode == "full":
        return [MaskItem(name="full", mask=np.ones(canvas_hw, dtype=bool), meta={"mask_source": "full"})]

    if args.mask_mode == "bbox":
        if not args.bbox:
            raise ValueError("--bbox x1,y1,x2,y2 is required when --mask-mode bbox.")
        coords = parse_bbox_str(args.bbox)
        return [MaskItem(name="bbox", mask=bbox_to_mask(canvas_hw, coords), meta={"mask_source": "bbox", "bbox_xyxy": list(coords)})]

    if args.mask_mode in {"yolo-union", "yolo-each"}:
        assert yolo_provider is not None
        submode = "union" if args.mask_mode == "yolo-union" else "each"
        # Run YOLO on original high-res image, then resize masks to canvas size
        items_orig = yolo_provider.predict_masks(orig_rgb, mode=submode)
        return [
            MaskItem(name=it.name, mask=resize_mask_nearest(it.mask, args.canvas_size), meta=it.meta)
            for it in items_orig
        ]

    raise ValueError(f"Unsupported --mask-mode: {args.mask_mode}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="DigiWatch CLI simulator using CLIP-UIE (winning model, Ecological Informatics 2026)."
    )
    p.add_argument("input", type=Path, help="Input image file or directory of images.")
    p.add_argument("-o", "--output", type=Path, default=Path("digiwatch_sim/outputs"), help="Output directory.")
    p.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS_PATH, help="Path to CLIP-UIE.pth checkpoint.")
    p.add_argument("--canvas-size", type=int, default=512, choices=[256, 512], help="Resized canvas size (paper Rank 1 = 512).")
    p.add_argument("--stride", type=int, default=64, choices=[64, 128, 256], help="Patch stride (64=25 patches [Rank 1], 128=9 patches [fast]).")
    p.add_argument("--steps", type=int, default=2000, help="DDPM diffusion steps (paper default = 2000).")
    p.add_argument("--batch-size", type=int, default=1, help="Patches per GPU batch (increase carefully for 8 GB VRAM).")
    p.add_argument("--fp16", action="store_true", help="Use CUDA float16 autocast to speed up inference.")
    p.add_argument("--device", type=str, default=None, help="Torch device override (e.g. cuda, cpu).")
    p.add_argument("--seed", type=int, default=42, help="Random seed for diffusion sampling.")
    p.add_argument("--skip-dehaze", action="store_true", help="Skip CLIP-UIE (run raw/no-dehazing baseline).")
    p.add_argument(
        "--pre-enhance",
        type=str,
        default="none",
        choices=["none", "dcp-clahe-wp"],
        help="Optional classical enhancement applied before CLIP-UIE (and matching).",
    )

    p.add_argument("--mask", type=Path, default=None, help="Binary mask PNG file (or folder of <stem>.png masks).")
    p.add_argument(
        "--mask-mode",
        type=str,
        default="full",
        choices=["full", "bbox", "yolo-union", "yolo-each"],
        help="Mask strategy when --mask is not given.",
    )
    p.add_argument("--bbox", type=str, default=None, help="Bounding box x1,y1,x2,y2 on the resized canvas (for --mask-mode bbox).")
    p.add_argument("--yolo-weights", type=Path, default=DEFAULT_YOLO_WEIGHTS, help="YOLO26s weights path.")
    p.add_argument("--yolo-conf", type=float, default=0.25, help="YOLO confidence threshold.")
    p.add_argument("--threshold", type=float, default=50.0, help="Bleaching %% threshold for binary label (paper = 50.0).")
    p.add_argument("--no-figures", action="store_true", help="Skip saving matplotlib comparison figures.")
    return p


def main() -> None:
    args = build_parser().parse_args()
    images = collect_images(args.input)
    if not images:
        raise SystemExit(f"No images found in {args.input}")

    args.output.mkdir(parents=True, exist_ok=True)

    dehazer: Optional[CLIPUIEDehazer] = None
    if not args.skip_dehaze:
        print(f"[INFO] Loading CLIP-UIE from {args.weights} (steps={args.steps}, fp16={args.fp16})...")
        dehazer = CLIPUIEDehazer(
            weights_path=args.weights,
            device=args.device,
            diffusion_steps=args.steps,
            seed=args.seed,
            load_weights=True,
        )
        print(f"[INFO] CLIP-UIE ready on {dehazer.device}.")

    yolo_provider: Optional[YOLOMaskProvider] = None
    if args.mask is None and args.mask_mode in {"yolo-union", "yolo-each"}:
        print(f"[INFO] Loading YOLO detector from {args.yolo_weights}...")
        yolo_provider = YOLOMaskProvider(args.yolo_weights, conf=args.yolo_conf)

    all_records: List[Dict] = []

    for img_path in images:
        t0 = time.perf_counter()
        pil_img = Image.open(img_path).convert("RGB")
        orig_rgb = np.asarray(pil_img, dtype=np.uint8)
        canvas_raw_rgb = resize_direct_lanczos(pil_img, size=args.canvas_size)
        if args.pre_enhance == "dcp-clahe-wp":
            canvas_rgb = enhance_dcp_clahe_wp(canvas_raw_rgb)
        else:
            canvas_rgb = canvas_raw_rgb

        if dehazer is not None:
            stride = min(args.stride, args.canvas_size)
            patches, coords = extract_patches(canvas_rgb, patch_size=256, stride=stride)
            print(f"[RUN] {img_path.name}: {len(patches)} patches ({args.canvas_size}x{args.canvas_size}, stride={stride})")
            enh_patches = dehazer.enhance_patches(
                patches, batch_size=args.batch_size, use_fp16=args.fp16, show_progress=True
            )
            enhanced_rgb = stitch_patches_mean(enh_patches, coords, canvas_shape=(args.canvas_size, args.canvas_size))
            title_suffix = f"(DCP→CLAHE→WP + CLIP-UIE, {len(patches)}p)" if args.pre_enhance != "none" else f"(CLIP-UIE, {len(patches)}p, s={stride})"
        else:
            enhanced_rgb = canvas_rgb.copy()
            title_suffix = "(DCP→CLAHE→WP only)" if args.pre_enhance != "none" else "(RAW baseline)"

        Image.fromarray(enhanced_rgb).save(args.output / f"{img_path.stem}_enhanced.png")

        mask_items = resolve_masks(img_path, orig_rgb, canvas_rgb, args, yolo_provider)
        if not mask_items:
            print(f"[WARN] {img_path.name}: no coral mask detected — skipping matching.")
            all_records.append({
                "image": img_path.name,
                "region": "none",
                "status": "no_detection",
                "elapsed_sec": round(time.perf_counter() - t0, 2),
            })
            continue

        for item in mask_items:
            if not np.any(item.mask):
                print(f"[WARN] {img_path.name} [{item.name}]: empty mask — skipped.")
                continue
            res = match_coralwatch(enhanced_rgb, item.mask, bleaching_threshold=args.threshold)
            tag = f"{img_path.stem}" if len(mask_items) == 1 else f"{img_path.stem}_{item.name}"
            matched_rgb = render_matched_overlay(enhanced_rgb, res)
            Image.fromarray(matched_rgb).save(args.output / f"{tag}_matched.png")

            if not args.no_figures:
                save_comparison_figure(
                    canvas_raw_rgb,
                    enhanced_rgb,
                    item.mask,
                    res,
                    args.output / f"{tag}_comparison.png",
                    title_suffix=title_suffix,
                )

            elapsed = round(time.perf_counter() - t0, 2)
            rec = {
                "image": img_path.name,
                "region": item.name,
                "mode": "raw_baseline" if args.skip_dehaze else f"clip_uie_s{args.stride}_t{args.steps}",
                "status": res.binary_label,
                "bleaching_pct": round(res.bleaching_pct, 2),
                "a2cbs_grade": res.a2cbs_grade,
                "dominant_series": res.dominant_series,
                "all_pale_tie": res.all_pale_tie,
                "bleached_pixels": res.bleached_pixels,
                "foreground_pixels": res.foreground_pixels,
                "grade_1": res.grade_counts["1"],
                "grade_2": res.grade_counts["2"],
                "grade_3": res.grade_counts["3"],
                "grade_4": res.grade_counts["4"],
                "grade_5": res.grade_counts["5"],
                "grade_6": res.grade_counts["6"],
                "votes_B": res.dominant_scores_3_to_6["B"],
                "votes_C": res.dominant_scores_3_to_6["C"],
                "votes_D": res.dominant_scores_3_to_6["D"],
                "votes_E": res.dominant_scores_3_to_6["E"],
                "elapsed_sec": elapsed,
            }
            all_records.append(rec)
            print(
                f"[OK] {img_path.name} [{item.name}] -> {res.binary_label.upper()} "
                f"({res.bleaching_pct:.2f}%, Grade {res.a2cbs_grade}, series {res.dominant_series}) in {elapsed}s"
            )

    json_path = args.output / "results.json"
    json_path.write_text(json.dumps(all_records, indent=2, ensure_ascii=False), encoding="utf-8")

    csv_path = args.output / "results.csv"
    if all_records:
        preferred = [
            "image", "region", "mode", "status", "bleaching_pct", "a2cbs_grade",
            "dominant_series", "all_pale_tie", "bleached_pixels", "foreground_pixels",
            "grade_1", "grade_2", "grade_3", "grade_4", "grade_5", "grade_6",
            "votes_B", "votes_C", "votes_D", "votes_E", "elapsed_sec",
        ]
        extras = sorted({k for r in all_records for k in r.keys()} - set(preferred))
        fieldnames = [k for k in preferred if any(k in r for r in all_records)] + extras
        with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(all_records)

    print(f"[DONE] Saved {len(all_records)} record(s) to {json_path} and {csv_path}")


if __name__ == "__main__":
    main()
