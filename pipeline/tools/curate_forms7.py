"""Curate the forms7 detector set: one copy per photo, real photos only, cap, soft coral.

Reads data/detector/forms7 (built by fetch_detector_datasets.py) and writes a new set,
data/detector/forms7_curated (images are hardlinks; nothing in forms7 is changed):

  1. one copy per original photo (all classes, `dedupe`): Roboflow exports hold augmented copies
     named "<photo>_jpg.rf.<hash>" (coral_species: ~9 copies per photo). The copy with the least
     black area is kept, and every original sits in ONE split (copies of one photo were spread
     over train/val/test, which leaks test photos into training).
     Then, for photos holding a class in `real_only_for` (default massive, brain), only real
     underwater photos are kept: black area <= max_black (cutout squares / rotation corners /
     specimens on black) and mean saturation >= min_saturation (grey museum skeletons).
     (A BioCLIP "real photo" score was tried first and did not separate these: dropped.)
  2. cap: classes in `cap` (e.g. massive: 1300) are cut down to about that many PHOTOS, split by
     split in the current train/val/test proportion. Only photos whose classes are ALL capped
     (and still above target) are dropped, at random (seeded): rarer classes never lose a photo.
  3. soft coral from the old project (Desktop/A2-CBS ... model1_morph7, class Soft_Coral):
     copies of the same photo (Roboflow hash / CoralWatch id) are merged, and a photo found in
     several splits goes to train only. Only TRAIN soft photos are augmented (flips, 90-degree
     turns, scale-crop, colour, blur, noise) up to `soft.train_target`; val/test keep originals.

  2b. `eval_min` (e.g. fan: {val: 5, test: 5}): if a class has fewer photos than that in val/test,
     random train photos holding it are moved there first, so the class can be scored.
  4. `augment_to` (e.g. fan: 200): rare classes are augmented in TRAIN (same augmentation as
     soft) until that many train photos hold the class; val/test are left as they are.

  python pipeline/tools/curate_forms7.py
Pixel checks are cached in <out>_photo_stats.csv; kept/dropped photos: <out>/curation.csv.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.config import PROJECT_ROOT, load_params  # noqa: E402

SPLITS = ("train", "val", "test")
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def imread(p: Path):
    return cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)


def imwrite(p: Path, img) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(p.suffix or ".jpg", img)[1].tofile(str(p))


def link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        dst.unlink()
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def read_labels(p: Path) -> list[tuple[int, float, float, float, float]]:
    out = []
    if p.exists():
        for line in p.read_text().splitlines():
            v = line.split()
            if len(v) == 5:
                out.append((int(v[0]), *map(float, v[1:])))
    return out


def label_text(boxes) -> str:
    return "".join(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for c, x, y, w, h in boxes)


def load_set(root: Path) -> tuple[list[str], dict]:
    names = yaml.safe_load((root / "data.yaml").read_text(encoding="utf-8"))["names"]
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names)]
    items = {}
    for s in SPLITS:
        for img in sorted((root / "images" / s).glob("*")) if (root / "images" / s).is_dir() else []:
            if img.suffix.lower() in IMG_EXT:
                items[(s, img.stem)] = {"split": s, "img": img,
                                        "boxes": read_labels(root / "labels" / s / f"{img.stem}.txt")}
    return names, items


# ----------------------------------------------------------------------------- 1) dedupe + real photos
AUG_COPY = re.compile(r"\.rf\.[0-9a-f]{20,}$")


def photo_stats(p: Path) -> tuple[float, float]:
    """(fraction of pure-black pixels, mean saturation). Black = cutout squares / rotation
    corners left by augmentation, or a specimen on black; low saturation = grey specimen photo."""
    im = imread(p)
    if im is None:
        return 1.0, 0.0
    sm = cv2.resize(im, (160, 160), interpolation=cv2.INTER_NEAREST)
    return float((sm.max(2) < 10).mean()), float(cv2.cvtColor(sm, cv2.COLOR_BGR2HSV)[..., 1].mean())


# ----------------------------------------------------------------------------- 3) soft + augment
def base_key(stem: str) -> str:
    """Same photo under another name: Roboflow '<x>_jpg.rf.<hash>' or CoralWatch '<uuid>'."""
    m = re.search(r"\.rf\.([0-9a-f]{20,})", stem)
    if m:
        return "rf:" + m.group(1)
    m = re.search(r"([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})", stem)
    return ("cw:" + m.group(1)) if m else stem


def old_soft(cfg: dict, names: list[str]) -> list[dict]:
    root = Path(cfg["old_dataset"])
    old_names, items = load_set(root)
    remap = {i: names.index(cfg["old_class_map"][n]) for i, n in enumerate(old_names)}
    soft_old = old_names.index(cfg["old_soft_class"])
    groups = defaultdict(list)
    for it in items.values():
        if any(b[0] == soft_old for b in it["boxes"]):
            groups[base_key(it["img"].stem)].append(it)
    out = []
    for key, its in groups.items():
        splits = {it["split"] for it in its}
        split = "train" if len(splits) > 1 else splits.pop()
        it = max(its, key=lambda x: len(x["boxes"]))     # one copy per photo
        out.append({"split": split, "img": it["img"], "key": key,
                    "boxes": [(remap[c], *b) for c, *b in it["boxes"]]})
    return out


def augment(img, boxes, rng: random.Random):
    """Random flip / 90-degree turn / scale-crop + colour, blur, noise. Boxes stay exact."""
    h, w = img.shape[:2]
    bx = [list(b) for b in boxes]
    if rng.random() < 0.5:                                   # horizontal flip
        img = img[:, ::-1]
        for b in bx:
            b[1] = 1 - b[1]
    if rng.random() < 0.3:                                   # vertical flip
        img = img[::-1]
        for b in bx:
            b[2] = 1 - b[2]
    k = rng.choice([0, 0, 1, 2, 3])                          # 90-degree turns (counter-clockwise)
    for _ in range(k):
        img = np.rot90(img)
        for b in bx:
            b[1], b[2], b[3], b[4] = b[2], 1 - b[1], b[4], b[3]
    if rng.random() < 0.6:                                   # scale-crop, keeps every box whole
        h, w = img.shape[:2]
        x0 = min(b[1] - b[3] / 2 for b in bx)
        y0 = min(b[2] - b[4] / 2 for b in bx)
        x1 = max(b[1] + b[3] / 2 for b in bx)
        y1 = max(b[2] + b[4] / 2 for b in bx)
        cx0, cy0 = rng.uniform(0, max(0, x0)), rng.uniform(0, max(0, y0))
        cx1, cy1 = rng.uniform(min(1, x1), 1), rng.uniform(min(1, y1), 1)
        if cx1 - cx0 > 0.3 and cy1 - cy0 > 0.3:
            img = img[int(cy0 * h):int(cy1 * h), int(cx0 * w):int(cx1 * w)]
            for b in bx:
                b[1] = (b[1] - cx0) / (cx1 - cx0)
                b[2] = (b[2] - cy0) / (cy1 - cy0)
                b[3] /= (cx1 - cx0)
                b[4] /= (cy1 - cy0)
    img = np.ascontiguousarray(img).astype(np.float32)
    img = img * rng.uniform(0.75, 1.25) + rng.uniform(-25, 25)          # brightness / contrast
    hsv = cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_BGR2HSV).astype(np.int16)
    hsv[..., 0] = (hsv[..., 0] + rng.randint(-8, 8)) % 180               # hue
    hsv[..., 1] = np.clip(hsv[..., 1] * rng.uniform(0.7, 1.3), 0, 255)   # saturation
    img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    if rng.random() < 0.3:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.5, 1.5))
    if rng.random() < 0.3:
        img = np.clip(img + np.random.default_rng(rng.randint(0, 1 << 30)).normal(0, 6, img.shape),
                      0, 255).astype(np.uint8)
    bx = [(int(b[0]), *[float(np.clip(v, 0, 1)) for v in b[1:]]) for b in bx]
    return img, bx


# ----------------------------------------------------------------------------- main
def main() -> None:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--set", action="append", default=[])
    known, _ = pre.parse_known_args()
    cfg = load_params(overrides=known.set).section("curate_forms7")

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", action="append", default=[], help="params override key=value")
    ap.add_argument("--device", default=cfg.get("device", 0))
    a = ap.parse_args()

    src, out = PROJECT_ROOT / cfg["in"], PROJECT_ROOT / cfg["out"]
    names, items = load_set(src)
    rng = random.Random(cfg.get("seed", 42))
    cache = out.parent / f"{out.name}_photo_stats.csv"
    decision = {k: "keep" for k in items}

    # 1) one copy per original photo, each original in ONE split, then real photos only --------
    # Roboflow exports name augmented copies "<photo>_jpg.rf.<hash>": same <photo> = same original.
    groups = defaultdict(list)
    for k in items:
        groups[AUG_COPY.sub("", k[1])].append(k)
    real_for = {names.index(c) for c in cfg.get("real_only_for") or []}
    stats_cache = {}
    if cache.exists():
        with open(cache, encoding="utf-8") as f:
            stats_cache = {r["path"]: (float(r["black"]), float(r["sat"])) for r in csv.DictReader(f)}
    n_checked = 0
    for base, ks in groups.items():
        classes = set().union(*({b[0] for b in items[k]["boxes"]} for k in ks))
        check = bool(real_for & classes)
        if check:
            for k in ks:
                pp = items[k]["img"].as_posix()
                if pp not in stats_cache:
                    stats_cache[pp] = photo_stats(items[k]["img"])
                    n_checked += 1
                    if n_checked % 1000 == 0:
                        print(f"    checked {n_checked} photos", flush=True)
        # split of the original: most copies; ties -> test, then val (keeps evaluation sets)
        sc = Counter(items[k]["split"] for k in ks)
        split = max(("test", "val", "train"), key=lambda s: sc[s])
        if cfg.get("dedupe", True):
            pick = min(ks, key=lambda k: (stats_cache.get(items[k]["img"].as_posix(), (0, 0))[0],
                                          items[k]["split"] != split, k[1]))
            for k in ks:
                if k != pick:
                    decision[k] = "drop_copy"
            items[pick]["split_out"] = split
            ks = [pick]
        for k in ks:
            if check:
                black, sat = stats_cache[items[k]["img"].as_posix()]
                if black > cfg["max_black"] or sat < cfg["min_saturation"]:
                    decision[k] = "drop_not_real"
    with open(cache, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path", "black", "sat"])
        w.writerows((pth, round(b, 4), round(s, 1)) for pth, (b, s) in sorted(stats_cache.items()))
    for it in items.values():
        it["split"] = it.get("split_out", it["split"])

    # 2) cap ---------------------------------------------------------------------------------
    caps = {names.index(c): n for c, n in (cfg.get("cap") or {}).items()}

    have = {(c, s): 0 for c in caps for s in SPLITS}
    for k, it in items.items():
        if decision[k] == "keep":
            for c in {b[0] for b in it["boxes"]} & set(caps):
                have[(c, it["split"])] += 1
    target = {}
    for c, total in caps.items():
        allc = sum(have[(c, s)] for s in SPLITS)
        for s in SPLITS:
            target[(c, s)] = have[(c, s)] if allc <= total else round(total * have[(c, s)] / allc)
    pool = [k for k, it in items.items() if decision[k] == "keep" and it["boxes"]
            and {b[0] for b in it["boxes"]} <= set(caps)]   # only capped classes in the photo
    rng.shuffle(pool)
    for k in pool:
        s, present = items[k]["split"], {b[0] for b in items[k]["boxes"]}
        if all(have[(c, s)] > target[(c, s)] for c in present):
            decision[k] = "drop_cap"
            for c in present:
                have[(c, s)] -= 1

    # 3) old soft coral joins the pool (augmented later, with augment_to) ------------------------
    soft_cfg = cfg.get("soft") or {}
    if soft_cfg.get("old_dataset") and Path(soft_cfg["old_dataset"]).is_dir():
        soft = old_soft(soft_cfg, names)
        for it in soft:
            k = ("oldsoft", it["img"].stem)
            items[k] = {"split": it["split"], "img": it["img"], "boxes": it["boxes"],
                        "stem": f"oldsoft__{it['img'].stem}"}
            decision[k] = "keep"
        print(f"soft (old project): {len(soft)} unique photos", flush=True)

    # 2a) new split per photo, stratified by the photo's rarest class ----------------------------
    ratio = cfg.get("split_ratio")
    if ratio:
        keep = [k for k in items if decision[k] == "keep"]
        n_cls = Counter(c for k in keep for c in {b[0] for b in items[k]["boxes"]})
        strata = defaultdict(list)
        for k in sorted(keep, key=lambda k: (str(k[0]), k[1])):
            cs = {b[0] for b in items[k]["boxes"]}
            strata[min(cs, key=lambda c: n_cls[c]) if cs else -1].append(k)
        sp_rng = random.Random(cfg.get("seed", 42) + 3)
        for ks in strata.values():
            sp_rng.shuffle(ks)
            n_te, n_va = round(len(ks) * ratio["test"]), round(len(ks) * ratio["val"])
            for i, k in enumerate(ks):
                items[k]["split"] = "test" if i < n_te else "val" if i < n_te + n_va else "train"
        print(f"new split {ratio}: {dict(Counter(items[k]['split'] for k in keep))} photos", flush=True)

    # 2b) rare classes: move train photos to val/test so they can be scored -----------------------
    ev_rng = random.Random(cfg.get("seed", 42) + 2)
    for cname, need in (cfg.get("eval_min") or {}).items():
        ci = names.index(cname)
        moved = Counter()
        for s in ("test", "val"):
            want = int(need.get(s, 0))
            have = sum(1 for k, it in items.items() if decision[k] == "keep" and it["split"] == s
                       and any(b[0] == ci for b in it["boxes"]))
            pool = sorted(k for k, it in items.items() if decision[k] == "keep" and it["split"] == "train"
                          and any(b[0] == ci for b in it["boxes"]))
            ev_rng.shuffle(pool)
            for k in pool[:max(0, want - have)]:
                items[k]["split"] = s
                moved[s] += 1
        print(f"{cname}: moved train -> {dict(moved)} (whole photos, other classes in them move too)",
              flush=True)

    # write ----------------------------------------------------------------------------------
    shutil.rmtree(out, ignore_errors=True)
    for k, it in items.items():
        if decision[k] != "keep":
            continue
        s, img = it["split"], it["img"]
        if "stem" in it:  # photo from the old project: labels already remapped in memory
            link(img, out / "images" / s / f"{it['stem']}{img.suffix.lower()}")
            (out / "labels" / s / f"{it['stem']}.txt").write_text(label_text(it["boxes"]))
            continue
        link(img, out / "images" / s / img.name)
        link(src / "labels" / img.parent.name / f"{img.stem}.txt", out / "labels" / s / f"{img.stem}.txt")

    soft_rows = []
    # 4) augment rare classes in TRAIN up to N photos (val/test untouched) -----------------------
    aug_rng = random.Random(cfg.get("seed", 42) + 1)
    for cname, target in (cfg.get("augment_to") or {}).items():
        ci = names.index(cname)
        pool, have = [], 0
        for lab in sorted((out / "labels" / "train").glob("*.txt")):
            bx = read_labels(lab)
            if not any(b[0] == ci for b in bx):
                continue
            have += 1
            if "__aug" not in lab.stem:
                img = next((out / "images" / "train").glob(f"{lab.stem}.*"), None)
                if img is not None:
                    pool.append((img, bx))
        need = max(0, target - have)
        for i in range(need if pool else 0):
            img_p, bx = pool[i % len(pool)]
            img = imread(img_p)
            if img is None:
                continue
            aimg, abox = augment(img, bx, aug_rng)
            stem = f"{img_p.stem}__aug{cname}{i:03d}"
            imwrite(out / "images" / "train" / f"{stem}.jpg", aimg)
            (out / "labels" / "train" / f"{stem}.txt").write_text(label_text(abox))
            soft_rows.append(("train", stem, f"augmented_{cname}"))
        print(f"{cname}: {have} train photos ({len(pool)} originals), +{need if pool else 0} augmented", flush=True)

    (out / "data.yaml").write_text(yaml.safe_dump(
        {"path": out.as_posix(), "train": "images/train", "val": "images/val", "test": "images/test",
         "nc": len(names), "names": names}, sort_keys=False), encoding="utf-8")
    with open(out / "curation.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["split", "stem", "decision", "note"])
        for k, it in items.items():
            w.writerow([it["split"], it.get("stem", it["img"].stem), decision[k], ""])
        for s, stem, d in soft_rows:
            w.writerow([s, stem, d if d.startswith("augmented_") else f"soft_{d}", ""])

    # report ---------------------------------------------------------------------------------
    print(f"\ndecisions: {dict(Counter(decision.values()))}")
    summary = {}
    print(f"{'class':10s} " + " ".join(f"{s:>12s}" for s in SPLITS) + "   photos   boxes")
    for ci, c in enumerate(names):
        cells, tp, tb = [], 0, 0
        for s in SPLITS:
            p = b = 0
            for lab in (out / "labels" / s).glob("*.txt") if (out / "labels" / s).is_dir() else []:
                cs = [bx[0] for bx in read_labels(lab)]
                b += cs.count(ci)
                p += ci in cs
            cells.append(f"{p:>5d}/{b:<6d}")
            tp, tb = tp + p, tb + b
            summary.setdefault(c, {})[s] = {"photos": p, "boxes": b}
        print(f"{c:10s} " + " ".join(cells) + f"   {tp:6d}  {tb:6d}")
    n = {s: len(list((out / "images" / s).glob("*"))) for s in SPLITS}
    print(f"images: {n}  -> {out.relative_to(PROJECT_ROOT).as_posix()}")
    (out / "summary.json").write_text(json.dumps({"images": n, "classes": summary}, indent=1))


if __name__ == "__main__":
    main()
