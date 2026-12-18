"""Build the binary (acropora vs other_coral) Coral Net v8 dataset by reusing
the already-enhanced images from data/detector/coralnet_v8_forms7_enh (hardlinks).

Classes (matching pipeline/params.yaml -> detector_datasets.binary / Model 1A):
  0: acropora     - 7 true Acropora spp. (abrotanoides, cervicornis, clathrata,
                    humilis, hyacinthus, palmata, prolifera)
  1: other_coral  - remaining 54 mapped species (incl. Pocillopora, Stylophora,
                    Seriatopora, branching Porites, Massive, Brain, Soft_Coral,
                    Fan_Gorgonian, Mushroom)
"""
from __future__ import annotations

import os
import shutil
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path

import yaml

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.config import PROJECT_ROOT  # noqa: E402
from common.utils import now_iso, write_json  # noqa: E402

CLASSES = ["acropora", "other_coral"]
ACROPORA_SPECIES = {
    "Acropora abrotanoides",
    "Acropora cervicornis",
    "Acropora clathrata",
    "Acropora humilis",
    "Acropora hyacinthus",
    "Acropora palmata",
    "Acropora prolifera",
}
ZIP_PATH = Path(r"C:\Users\Administrator\Downloads\Coral Net.v8-final-dataset.yolo26.zip")
SRC_ENH = PROJECT_ROOT / "data" / "detector" / "coralnet_v8_forms7_enh"
OUT_DIR = PROJECT_ROOT / "data" / "detector" / "coralnet_v8_binary_enh"
DST_TO_ZIP_SPLIT = {"train": "train", "val": "valid", "test": "test"}


def _link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def main() -> None:
    t0 = time.perf_counter()
    if not SRC_ENH.is_dir():
        raise SystemExit(f"enhanced source dataset not found: {SRC_ENH}")
    if not ZIP_PATH.is_file():
        raise SystemExit(f"zip not found: {ZIP_PATH}")

    for sp in DST_TO_ZIP_SPLIT:
        (OUT_DIR / "images" / sp).mkdir(parents=True, exist_ok=True)
        (OUT_DIR / "labels" / sp).mkdir(parents=True, exist_ok=True)

    stats = {}
    with zipfile.ZipFile(ZIP_PATH) as zf:
        src_names = list(yaml.safe_load(zf.read("data.yaml"))["names"])
        acropora_ids = {i for i, nm in enumerate(src_names) if nm in ACROPORA_SPECIES}
        assert len(acropora_ids) == 7, f"expected 7 Acropora species, found {len(acropora_ids)}"

        for sp, zip_sp in DST_TO_ZIP_SPLIT.items():
            img_counts: Counter[str] = Counter()
            box_counts: Counter[str] = Counter()
            species_counts: Counter[str] = Counter()

            lbl_files = sorted((SRC_ENH / "labels" / sp).glob("*.txt"))
            for lbl_src in lbl_files:
                stem = lbl_src.stem
                img_src = SRC_ENH / "images" / sp / f"{stem}.jpg"
                if not img_src.is_file():
                    raise FileNotFoundError(f"missing image: {img_src}")

                zip_lbl = f"{zip_sp}/labels/{stem}.txt"
                raw_ids = {int(l.split()[0]) for l in zf.read(zip_lbl).decode("utf-8", errors="ignore").splitlines() if l.split()}
                bin_ids = {0 if sid in acropora_ids else 1 for sid in raw_ids}
                if len(bin_ids) != 1:
                    raise ValueError(f"mixed binary classes in {zip_lbl}: {raw_ids}")
                target_id = next(iter(bin_ids))
                for sid in raw_ids:
                    if sid in acropora_ids:
                        species_counts[src_names[sid]] += 1

                out_lines = []
                for line in lbl_src.read_text(encoding="utf-8").splitlines():
                    parts = line.split()
                    if len(parts) == 5:
                        out_lines.append(f"{target_id} {' '.join(parts[1:])}")
                        box_counts[CLASSES[target_id]] += 1

                (OUT_DIR / "labels" / sp / f"{stem}.txt").write_text("\n".join(out_lines) + "\n", encoding="utf-8")
                _link_or_copy(img_src, OUT_DIR / "images" / sp / f"{stem}.jpg")
                img_counts[CLASSES[target_id]] += 1

            stats[sp] = {
                "images": len(lbl_files),
                "images_per_class": {c: img_counts[c] for c in CLASSES},
                "boxes": sum(box_counts.values()),
                "boxes_per_class": {c: box_counts[c] for c in CLASSES},
                "acropora_images_by_species": dict(sorted(species_counts.items())),
            }
            print(
                f"[{sp:5s}] imgs={len(lbl_files):5d} "
                f"(acropora={img_counts['acropora']:4d}, other={img_counts['other_coral']:5d}) | "
                f"boxes=(acropora={box_counts['acropora']:4d}, other={box_counts['other_coral']:5d})"
            )

    data_yaml = {
        "path": OUT_DIR.resolve().as_posix(),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": 2,
        "names": CLASSES,
    }
    (OUT_DIR / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8")

    summary = {
        "created_at": now_iso(),
        "source_enhanced": str(SRC_ENH),
        "classes": CLASSES,
        "acropora_species": sorted(ACROPORA_SPECIES),
        "splits": stats,
        "duration_s": round(time.perf_counter() - t0, 2),
    }
    write_json(OUT_DIR / "summary.json", summary)
    print(f"Done in {summary['duration_s']}s -> {OUT_DIR / 'data.yaml'}")


if __name__ == "__main__":
    main()
