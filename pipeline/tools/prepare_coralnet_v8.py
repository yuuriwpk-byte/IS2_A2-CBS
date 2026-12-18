"""Prepare Coral Net v8 YOLO26 zip into a 7-class detection dataset enhanced with DCP -> CLAHE -> WP99.

Reads directly from the Roboflow zip archive (no intermediate full extraction):
  1. Maps 61/101 coral species into the 7 A2-CBS growth-form classes:
       0: Staghorn
       1: Table
       2: Massive
       3: Brain
       4: Soft_Coral
       5: Fan_Gorgonian
       6: Mushroom
     (Drops 40 non-matching species such as foliose/encrusting/cup corals.)
  2. Converts polygon segmentation annotations (class x1 y1 ...) into
     clipped YOLO bounding boxes (class cx cy w h).
  3. Runs the A2-CBS Enhancement System (DCP -> CLAHE -> WP99) on each kept
     image using parameters from pipeline/params.yaml -> enhancement.
  4. Writes images/{train,val,test}, labels/{train,val,test}, data.yaml,
     summary.json, and a few visual verification samples with bboxes.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.config import PROJECT_ROOT, load_params  # noqa: E402
from common.enhancement import (  # noqa: E402
    EnhancementConfig,
    EnhancementSystem,
    write_image_rgb,
)
from common.utils import now_iso, write_json  # noqa: E402

CLASSES: list[str] = [
    "Staghorn",
    "Table",
    "Massive",
    "Brain",
    "Soft_Coral",
    "Fan_Gorgonian",
    "Mushroom",
]
CLASS_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(CLASSES)}

# 61/101 species mapped to the 7 growth forms (Strict + non-Acropora branching)
SPECIES_MAP: dict[str, str] = {
    # 0. Staghorn (branching Acropora + branching/bushy hard corals)
    "Acropora cervicornis": "Staghorn",
    "Acropora prolifera": "Staghorn",
    "Acropora abrotanoides": "Staghorn",
    "Acropora humilis": "Staghorn",
    "Pocillopora aliciae": "Staghorn",
    "Pocillopora damicornis": "Staghorn",
    "Pocillopora grandis": "Staghorn",
    "Pocillopora verrucosa": "Staghorn",
    "Seriatopora hystrix": "Staghorn",
    "Stylophora pistillata": "Staghorn",
    "Porites compressa": "Staghorn",
    "Porites cylindrica": "Staghorn",
    # 1. Table (tabular / elkhorn Acropora)
    "Acropora clathrata": "Table",
    "Acropora hyacinthus": "Table",
    "Acropora palmata": "Table",
    # 2. Massive (boulder / dome / submassive corals)
    "Acanthastrea echinata": "Massive",
    "Astrea curta": "Massive",
    "Bernardpora stutchburyi": "Massive",
    "Blastomussa omanensis": "Massive",
    "Coeloseris mayeri": "Massive",
    "Dichocoenia stokesi": "Massive",
    "Dichocoenia stokesii": "Massive",
    "Diploastrea heliopora": "Massive",
    "Dipsastraea favus": "Massive",
    "Dipsastraea pallida": "Massive",
    "Favia fragum": "Massive",
    "Gardineroseris planulata": "Massive",
    "Goniastrea stelligera": "Massive",
    "Goniopora lobata": "Massive",
    "Leptastrea purpurea": "Massive",
    "Montastraea cavernosa": "Massive",
    "Orbicella annularis": "Massive",
    "Orbicella franksi": "Massive",
    "Paragoniastrea russelli": "Massive",
    "Paramontastraea peresi": "Massive",
    "Plerogyra sinuosa": "Massive",
    "Plesiastrea versipora": "Massive",
    "Porites astreoides": "Massive",
    "Porites lobata": "Massive",
    "Siderastrea radians": "Massive",
    "Siderastrea siderea": "Massive",
    "Stephanocoenia intersepta": "Massive",
    # 3. Brain (meandroid / grooved corals)
    "Platygyra daedalea": "Brain",
    "Leptoria phrygia": "Brain",
    "Meandrina meandrites": "Brain",
    "Pseudodiploria clivosa": "Brain",
    "Oulophyllia crispa": "Brain",
    "Isophyllia rigida": "Brain",
    "Isophyllia sinuosa": "Brain",
    "Coscinaraea monile": "Brain",
    # 4. Soft_Coral (Alcyonacea / octocoral soft corals)
    "Sinularia brassica": "Soft_Coral",
    "Carijoa riisei": "Soft_Coral",
    # 5. Fan_Gorgonian (branching octocoral / gorgonian; no Gorgonia/Plexaura in source zip)
    "Corallium rubrum": "Fan_Gorgonian",
    # 6. Mushroom (Fungiidae & solitary disc/mushroom corals)
    "Fungia fungites": "Mushroom",
    "Cycloseris mokai": "Mushroom",
    "Cycloseris vaughani": "Mushroom",
    "Herpolitha limax": "Mushroom",
    "Sandalolitha robusta": "Mushroom",
    "Homophyllia australis": "Mushroom",
    "Scolymia cubensis": "Mushroom",
    "Trachyphyllia geoffroyi": "Mushroom",
}

SPLIT_MAP = {"train": "train", "valid": "val", "test": "test"}


def _line_to_bbox(parts: list[str], min_size: float = 1e-4) -> tuple[float, float, float, float] | None:
    """Convert a YOLO bbox (5 tokens) or polygon (1 + 2k tokens) line into (cx, cy, w, h)."""
    coords = [float(v) for v in parts[1:]]
    if len(coords) == 4:
        cx, cy, w, h = coords
        x1 = max(0.0, min(1.0, cx - w / 2.0))
        y1 = max(0.0, min(1.0, cy - h / 2.0))
        x2 = max(0.0, min(1.0, cx + w / 2.0))
        y2 = max(0.0, min(1.0, cy + h / 2.0))
    elif len(coords) >= 6 and len(coords) % 2 == 0:
        xs = coords[0::2]
        ys = coords[1::2]
        x1 = max(0.0, min(1.0, min(xs)))
        y1 = max(0.0, min(1.0, min(ys)))
        x2 = max(0.0, min(1.0, max(xs)))
        y2 = max(0.0, min(1.0, max(ys)))
    else:
        return None
    bw = x2 - x1
    bh = y2 - y1
    if bw < min_size or bh < min_size:
        return None
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0, bw, bh)


def _draw_sample(orig_rgb: np.ndarray, enh_rgb: np.ndarray, boxes: list[tuple[int, float, float, float, float]]) -> np.ndarray:
    vis = enh_rgb.copy()
    h, w = vis.shape[:2]
    for cid, cx, cy, bw, bh in boxes:
        x1 = int(round((cx - bw / 2.0) * w))
        y1 = int(round((cy - bh / 2.0) * h))
        x2 = int(round((cx + bw / 2.0) * w))
        y2 = int(round((cy + bh / 2.0) * h))
        cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 220, 40), 2)
        cv2.putText(vis, CLASSES[cid], (max(2, x1), max(18, y1 + 16)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 220, 40), 2, cv2.LINE_AA)
    return np.hstack([orig_rgb, vis])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--zip", dest="zip_path",
                    default=r"C:\Users\Administrator\Downloads\Coral Net.v8-final-dataset.yolo26.zip",
                    help="path to Coral Net v8 YOLO26 zip archive")
    ap.add_argument("--out", default="data/detector/coralnet_v8_forms7_enh",
                    help="output dataset folder (relative to project root or absolute)")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4),
                    help="worker threads for DCP -> CLAHE -> WP99 enhancement")
    ap.add_argument("--jpeg-quality", type=int, default=95)
    ap.add_argument("--no-enhance", action="store_true", help="skip enhancement (copy raw images)")
    ap.add_argument("--overwrite", action="store_true", help="overwrite already-processed files")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="params.yaml override")
    args = ap.parse_args()

    zip_path = Path(args.zip_path)
    if not zip_path.is_file():
        raise SystemExit(f"zip not found: {zip_path}")

    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    for dst_split in SPLIT_MAP.values():
        (out_dir / "images" / dst_split).mkdir(parents=True, exist_ok=True)
        (out_dir / "labels" / dst_split).mkdir(parents=True, exist_ok=True)

    params = load_params(overrides=args.set)
    enh_cfg = EnhancementConfig.from_params(params)
    system = None if args.no_enhance else EnhancementSystem(enh_cfg)

    t0 = time.perf_counter()
    print(f"Source zip : {zip_path}")
    print(f"Output dir : {out_dir}")
    print(f"Enhancement: {'OFF' if args.no_enhance else ' -> '.join(s.upper() for s in enh_cfg.order)}")
    print(f"Workers    : {max(1, args.workers)}")

    stats: dict[str, Any] = {}
    samples_saved = 0
    seen_sample_classes: set[int] = set()
    samples_dir = out_dir / "_samples"

    def _process_one(
        raw_bytes: bytes,
        img_dst: Path,
        lbl_dst: Path,
        boxes: list[tuple[int, float, float, float, float]],
        save_sample_path: Path | None,
    ) -> None:
        if system is not None:
            bgr = cv2.imdecode(np.frombuffer(raw_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
            if bgr is None:
                raise ValueError(f"failed to decode image for {img_dst.name}")
            orig_rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            enh_rgb = system.enhance(orig_rgb, color_order="rgb")
            assert isinstance(enh_rgb, np.ndarray)
            write_image_rgb(img_dst, enh_rgb, jpeg_quality=args.jpeg_quality)
            if save_sample_path is not None:
                write_image_rgb(save_sample_path, _draw_sample(orig_rgb, enh_rgb, boxes), jpeg_quality=92)
        else:
            img_dst.write_bytes(raw_bytes)
        lines = [f"{cid} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}" for cid, cx, cy, bw, bh in boxes]
        lbl_dst.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with zipfile.ZipFile(zip_path) as zf:
        src_yaml = yaml.safe_load(zf.read("data.yaml"))
        src_names: list[str] = list(src_yaml["names"])
        src_id_to_target: dict[int, int] = {
            i: CLASS_TO_ID[SPECIES_MAP[nm]] for i, nm in enumerate(src_names) if nm in SPECIES_MAP
        }
        dropped_species = sorted(nm for nm in src_names if nm not in SPECIES_MAP)
        all_entries = set(zf.namelist())

        workers = max(1, args.workers)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for src_split, dst_split in SPLIT_MAP.items():
                lbl_entries = sorted(
                    n for n in all_entries if n.startswith(f"{src_split}/labels/") and n.endswith(".txt")
                )
                box_counts: Counter[str] = Counter()
                img_counts: Counter[str] = Counter()
                kept = 0
                skipped_existing = 0
                dropped_unmapped = 0
                dropped_missing_img = 0
                dropped_degenerate = 0
                pending = []

                ts = time.perf_counter()
                for lbl_entry in lbl_entries:
                    txt = zf.read(lbl_entry).decode("utf-8", errors="ignore").strip()
                    if not txt:
                        dropped_unmapped += 1
                        continue
                    boxes: list[tuple[int, float, float, float, float]] = []
                    has_unmapped = False
                    for line in txt.splitlines():
                        parts = line.split()
                        if not parts:
                            continue
                        sid = int(parts[0])
                        tid = src_id_to_target.get(sid)
                        if tid is None:
                            has_unmapped = True
                            continue
                        bb = _line_to_bbox(parts)
                        if bb is None:
                            dropped_degenerate += 1
                            continue
                        boxes.append((tid, *bb))

                    if not boxes or has_unmapped:
                        dropped_unmapped += 1
                        continue

                    stem = Path(lbl_entry).stem
                    img_entry = f"{src_split}/images/{stem}.jpg"
                    if img_entry not in all_entries:
                        dropped_missing_img += 1
                        continue

                    kept += 1
                    for cid, *_ in boxes:
                        box_counts[CLASSES[cid]] += 1
                    for cid in {b[0] for b in boxes}:
                        img_counts[CLASSES[cid]] += 1

                    img_dst = out_dir / "images" / dst_split / f"{stem}.jpg"
                    lbl_dst = out_dir / "labels" / dst_split / f"{stem}.txt"
                    if not args.overwrite and img_dst.is_file() and lbl_dst.is_file():
                        skipped_existing += 1
                        continue

                    sample_path: Path | None = None
                    first_cid = boxes[0][0]
                    if dst_split == "val" and first_cid not in seen_sample_classes and samples_saved < 7:
                        seen_sample_classes.add(first_cid)
                        samples_saved += 1
                        sample_path = samples_dir / f"sample_{first_cid}_{CLASSES[first_cid]}.jpg"

                    raw_bytes = zf.read(img_entry)
                    pending.append(pool.submit(_process_one, raw_bytes, img_dst, lbl_dst, boxes, sample_path))

                    if len(pending) >= 128:
                        for fut in pending:
                            fut.result()
                        pending.clear()
                        if kept % 1024 < 128:
                            print(f"  [{dst_split:5s}] processed {kept} kept images ({time.perf_counter() - ts:.1f}s)")

                for fut in pending:
                    fut.result()
                pending.clear()

                dt = round(time.perf_counter() - ts, 1)
                stats[dst_split] = {
                    "source_files": len(lbl_entries),
                    "kept_images": kept,
                    "skipped_existing": skipped_existing,
                    "dropped_unmapped_or_empty": dropped_unmapped,
                    "dropped_missing_img": dropped_missing_img,
                    "dropped_degenerate_boxes": dropped_degenerate,
                    "total_boxes": sum(box_counts.values()),
                    "boxes_per_class": {c: box_counts[c] for c in CLASSES},
                    "images_per_class": {c: img_counts[c] for c in CLASSES},
                    "duration_s": dt,
                }
                print(
                    f"[DONE {dst_split:5s}] kept={kept}/{len(lbl_entries)} boxes={sum(box_counts.values())} "
                    f"skip={skipped_existing} ({dt}s)"
                )

    data_yaml = {
        "path": out_dir.resolve().as_posix(),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(CLASSES),
        "names": CLASSES,
    }
    (out_dir / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False, allow_unicode=True), encoding="utf-8")

    summary = {
        "created_at": now_iso(),
        "source_zip": str(zip_path),
        "classes": CLASSES,
        "mapped_species_count": len(SPECIES_MAP),
        "dropped_species_count": len(dropped_species),
        "species_map": SPECIES_MAP,
        "dropped_species": dropped_species,
        "enhanced": not args.no_enhance,
        "enhancement_config": None if args.no_enhance else enh_cfg.to_dict(),
        "splits": stats,
        "total_duration_s": round(time.perf_counter() - t0, 1),
    }
    write_json(out_dir / "summary.json", summary)
    print(f"\nAll done in {summary['total_duration_s']}s -> {out_dir / 'data.yaml'}")


if __name__ == "__main__":
    main()
