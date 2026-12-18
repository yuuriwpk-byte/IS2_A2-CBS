"""Train the Model 1 detector (YOLO26s) and score it on the held-out test split.

Defaults come from pipeline/params.yaml -> train_detector (data = forms7_curated).
  1. ultralytics train  -> models/detector/runs/<name>/  (weights/best.pt, results.csv, plots)
  2. copy best.pt       -> train_detector.best_to
  3. val on split=test  -> models/detector/runs/<name>/test_metrics.json (per class P/R/mAP)
The test split is used once, at the end; early stopping and best.pt use val only.

  python pipeline/tools/train_detector.py
  python pipeline/tools/train_detector.py --epochs 1 --name smoke     # quick check
  python pipeline/tools/train_detector.py --test-only                 # re-score best_to on test
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.config import PROJECT_ROOT, load_params  # noqa: E402

TRAIN_KEYS = ["epochs", "patience", "imgsz", "batch", "workers", "seed", "cos_lr", "close_mosaic",
              "degrees", "flipud", "fliplr", "scale", "mosaic", "mixup", "hsv_h", "hsv_s", "hsv_v"]


def test_metrics(weights: Path, data: Path, cfg: dict, out: Path) -> dict:
    from ultralytics import YOLO
    m = YOLO(str(weights))
    r = m.val(data=str(data), split="test", imgsz=cfg["imgsz"], batch=cfg["batch"], device=cfg["device"],
              project=str(out.parent), name=out.name + "_test", exist_ok=True, plots=True, verbose=False)
    names = r.names
    per = {}
    for i, c in enumerate(r.box.ap_class_index):
        p, rc, ap50, ap = r.box.class_result(i)
        per[names[int(c)]] = {"precision": round(float(p), 4), "recall": round(float(rc), 4),
                              "mAP50": round(float(ap50), 4), "mAP50_95": round(float(ap), 4)}
    res = {"weights": weights.relative_to(PROJECT_ROOT).as_posix(), "split": "test",
           "all": {"precision": round(float(r.box.mp), 4), "recall": round(float(r.box.mr), 4),
                   "mAP50": round(float(r.box.map50), 4), "mAP50_95": round(float(r.box.map), 4)},
           "per_class": per}
    (out / "test_metrics.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(f"\nTEST  all: P={res['all']['precision']:.3f} R={res['all']['recall']:.3f} "
          f"mAP50={res['all']['mAP50']:.3f} mAP50-95={res['all']['mAP50_95']:.3f}")
    for c, v in per.items():
        print(f"  {c:10s} P={v['precision']:.3f} R={v['recall']:.3f} mAP50={v['mAP50']:.3f} "
              f"mAP50-95={v['mAP50_95']:.3f}")
    return res


def main() -> None:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--set", action="append", default=[])
    known, _ = pre.parse_known_args()
    cfg = dict(load_params(overrides=known.set).section("train_detector"))

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", action="append", default=[], help="params override key=value")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--name")
    ap.add_argument("--test-only", action="store_true")
    a = ap.parse_args()
    if a.epochs:
        cfg["epochs"] = a.epochs
    if a.name:
        cfg["name"] = a.name

    data = PROJECT_ROOT / cfg["data"]
    runs = PROJECT_ROOT / "models" / "detector" / "runs"
    run = runs / cfg["name"]
    best_to = PROJECT_ROOT / cfg["best_to"]
    if a.name and not a.test_only:   # a side run must not overwrite the main weights
        best_to = run / "best.pt"

    if not a.test_only:
        from ultralytics import YOLO
        model = YOLO(str(PROJECT_ROOT / cfg["model"]))
        model.train(data=str(data), project=str(runs), name=cfg["name"], exist_ok=True,
                    device=cfg["device"], **{k: cfg[k] for k in TRAIN_KEYS if k in cfg})
        best = run / "weights" / "best.pt"
        if best_to != best:
            best_to.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(best, best_to)
        print(f"best weights -> {best_to.relative_to(PROJECT_ROOT).as_posix()}")
    test_metrics(best_to, data, cfg, run)


if __name__ == "__main__":
    main()
