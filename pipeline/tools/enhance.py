"""CLI for the A2-CBS underwater image enhancement system (DCP -> CLAHE -> WP99).

Reads default parameters from ``pipeline/params.yaml`` -> ``enhancement``.
Supports both a single image file and a directory (optional recursive batch).

Examples (run from the project root)
------------------------------------
  # Single image
  python pipeline/tools/enhance.py --input path/to/coral.jpg --output out/coral_enh.png

  # Single image with intermediate stages + 4-panel comparison strip
  python pipeline/tools/enhance.py --input path/to/coral.jpg --output out/coral_enh.png --save-stages --save-comparison

  # Batch folder (recursive, preserves subfolder layout)
  python pipeline/tools/enhance.py --input data/raw/coralwatch/images --output data/processed/enhanced --recursive

  # Override parameters without editing params.yaml
  python pipeline/tools/enhance.py --input in.jpg --output out.png --set enhancement.clahe.clip_limit=3.0 --set enhancement.dcp.omega=0.9
"""
from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

# Allow running directly: python pipeline/tools/enhance.py
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.config import load_params  # noqa: E402
from common.enhancement import EnhancementConfig, EnhancementSystem  # noqa: E402
from common.utils import now_iso, write_json  # noqa: E402


def _collect_images(folder: Path, extensions: set[str], recursive: bool) -> list[Path]:
    iterator = folder.rglob("*") if recursive else folder.glob("*")
    return sorted(p for p in iterator if p.is_file() and p.suffix.lower() in extensions)


def _resolve_output_path(
    src: Path,
    src_root: Path,
    out_root: Path,
    suffix: str,
    forced_ext: str | None,
) -> Path:
    rel = src.relative_to(src_root)
    ext = forced_ext if forced_ext else src.suffix
    if ext and not ext.startswith("."):
        ext = "." + ext
    return out_root / rel.parent / f"{src.stem}{suffix}{ext}"


def main() -> None:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--params", default=None)
    pre.add_argument("--set", action="append", default=[])
    known, _ = pre.parse_known_args()

    params = load_params(known.params, known.set)
    enh_section = params.section("enhancement")
    io_cfg = enh_section.get("io") or {}
    extensions = {e.lower() for e in params.get("image_extensions", [".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"])}

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", "-i", required=True, help="input image file or directory")
    ap.add_argument("--output", "-o", default=str(io_cfg.get("out", "data/processed/enhanced")),
                    help="output image file (when input is a file) or output directory")
    ap.add_argument("--recursive", "-r", action="store_true", help="scan subdirectories when input is a folder")
    ap.add_argument("--limit", type=int, default=None, help="process at most N images (useful for quick checks)")
    ap.add_argument("--save-stages", action="store_true", help="save intermediate images (1_dcp, 2_clahe, 3_wp99)")
    ap.add_argument("--save-maps", action="store_true", help="save DCP dark-channel and transmission maps")
    ap.add_argument("--save-comparison", action="store_true", help="save side-by-side Original|DCP|CLAHE|WP99 strip")
    ap.add_argument("--suffix", default=str(io_cfg.get("suffix", "")), help="filename suffix in batch mode")
    ap.add_argument("--ext", default=io_cfg.get("ext"), help="force output extension, e.g. .png")
    ap.add_argument("--workers", type=int, default=int(io_cfg.get("workers", 4)), help="worker threads for batch mode")
    ap.add_argument("--overwrite", action="store_true", help="overwrite existing output files")
    ap.add_argument("--params", default=None, help="alternative params.yaml path")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a params.yaml value")
    args = ap.parse_args()

    cfg = EnhancementConfig.from_params(params)
    system = EnhancementSystem(cfg)
    jpeg_quality = int(io_cfg.get("jpeg_quality", 95))
    comp_max_w = int(io_cfg.get("comparison_max_width", 640))

    inp = Path(args.input)
    out = Path(args.output)
    if not inp.exists():
        raise SystemExit(f"input path does not exist: {inp}")

    seq_str = " -> ".join(s.upper() for s in cfg.order)
    print(f"Enhancement System: {seq_str}")

    t_all = time.perf_counter()

    # ----------------------------------------------------------------- Single file
    if inp.is_file():
        if out.suffix == "" or out.is_dir():
            out_file = _resolve_output_path(inp, inp.parent, out, args.suffix, args.ext)
        else:
            out_file = out

        if out_file.exists() and not args.overwrite:
            print(f"[SKIP] {out_file} already exists (pass --overwrite to replace).")
            return

        stages_dir = out_file.parent / "stages" if args.save_stages else None
        comp_path = out_file.parent / "comparisons" / f"{inp.stem}_comparison.png" if args.save_comparison else None

        rec = system.enhance_file(
            inp,
            out_file,
            save_stages_dir=stages_dir,
            save_maps=args.save_maps,
            save_comparison_path=comp_path,
            jpeg_quality=jpeg_quality,
            comparison_max_width=comp_max_w,
        )
        print(f"[OK] {inp.name} -> {out_file} ({rec['width']}x{rec['height']}, {rec['duration_ms']:.1f} ms)")
        wp_info = rec["diagnostics"]["stages"].get("wp99")
        if wp_info:
            print(f"     WP99 gains RGB: {wp_info['gains_rgb']}  (p{wp_info['percentile']}={wp_info['white_point_rgb']})")
        if rec["comparison"]:
            print(f"     comparison: {rec['comparison']}")
        return

    # ----------------------------------------------------------------- Batch folder
    files = _collect_images(inp, extensions, recursive=args.recursive)
    if args.limit is not None:
        files = files[: max(0, args.limit)]
    if not files:
        raise SystemExit(f"no images found in {inp} (recursive={args.recursive})")

    out.mkdir(parents=True, exist_ok=True)
    print(f"Found {len(files)} image(s) in {inp} -> {out} (workers={max(1, args.workers)})")

    results: list[dict[str, Any]] = []
    skipped = 0
    failed: list[dict[str, str]] = []

    def _job(src: Path) -> tuple[str, Any]:
        dst = _resolve_output_path(src, inp, out, args.suffix, args.ext)
        if dst.exists() and not args.overwrite:
            return "skip", str(src)
        rel_parent = src.relative_to(inp).parent
        stages_dir = (out / "_stages" / rel_parent) if args.save_stages else None
        comp_path = (out / "_comparisons" / rel_parent / f"{src.stem}_comparison.png") if args.save_comparison else None
        rec = system.enhance_file(
            src,
            dst,
            save_stages_dir=stages_dir,
            save_maps=args.save_maps,
            save_comparison_path=comp_path,
            jpeg_quality=jpeg_quality,
            comparison_max_width=comp_max_w,
        )
        return "ok", rec

    workers = max(1, args.workers)
    if workers == 1:
        for idx, src in enumerate(files, start=1):
            try:
                kind, payload = _job(src)
                if kind == "skip":
                    skipped += 1
                else:
                    results.append(payload)
            except Exception as exc:
                failed.append({"input": str(src), "error": str(exc)})
                print(f"[ERR] {src.name}: {exc}")
            if idx % 25 == 0 or idx == len(files):
                print(f"  progress: {idx}/{len(files)} (ok={len(results)}, skip={skipped}, err={len(failed)})")
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            fut_map = {pool.submit(_job, src): src for src in files}
            for idx, fut in enumerate(as_completed(fut_map), start=1):
                src = fut_map[fut]
                try:
                    kind, payload = fut.result()
                    if kind == "skip":
                        skipped += 1
                    else:
                        results.append(payload)
                except Exception as exc:
                    failed.append({"input": str(src), "error": str(exc)})
                    print(f"[ERR] {src.name}: {exc}")
                if idx % 25 == 0 or idx == len(files):
                    print(f"  progress: {idx}/{len(files)} (ok={len(results)}, skip={skipped}, err={len(failed)})")

    total_s = round(time.perf_counter() - t_all, 2)
    summary = {
        "created_at": now_iso(),
        "sequence": list(cfg.order),
        "config": cfg.to_dict(),
        "input": str(inp.resolve()),
        "output": str(out.resolve()),
        "total_found": len(files),
        "processed": len(results),
        "skipped": skipped,
        "failed": len(failed),
        "duration_s": total_s,
        "mean_ms_per_image": round(sum(r["duration_ms"] for r in results) / len(results), 2) if results else 0.0,
        "errors": failed,
        "items": results,
    }
    summary_path = out / "enhancement_summary.json"
    write_json(summary_path, summary)
    print(f"\nDone in {total_s:.2f}s | ok={len(results)} skip={skipped} err={len(failed)} | summary={summary_path}")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
