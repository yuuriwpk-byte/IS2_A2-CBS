"""AI pre-labelling: give a growth form (forms7) to coral boxes that only say "coral".

Many detector sources label every colony but not its growth form (Acropora, Pocillopora,
"coral", ...). Those photos are left out of forms7 (complete_only). This tool proposes a form
for each such box with TWO independent models and keeps only the boxes they agree on:

  1. the old 7-class YOLO26s (Desktop/A2-CBS model1_morph7_70e, copied to models/detector/)
     run on the whole photo; its box with the best IoU to ours gives class + confidence
  2. BioCLIP (imageomics/bioclip, zero-shot) on the crop of our box, scored against
     text prompts for each form (prelabel_forms.prompts)

  auto  = same form from both, YOLO conf >= yolo_min and BioCLIP prob >= clip_min
  check = everything else
A spot check showed ~70% of "auto" boxes right (fan worms, bare skeletons and fire coral
slip through), so the crops are sorted into folders for a person to confirm (see below).

A photo enters forms7 only if ALL its corals end up with a form (known from the source,
auto, or confirmed by a person), so unlabelled colonies never become "background". Photos
holding a class that is none of the 7 forms (prelabel_forms.not_forms7) are skipped. Only
the train split is pre-labelled: val/test stay human-labelled so scores are not inflated.

Output
  data/labels/forms7_prelabel.csv          one row per box: both models' answers + decision
  data/review/forms7_prelabel/
    auto/<form>/<id>.jpg     both models agree -> used as <form> (move it away if wrong)
    check/<guess>/<id>.jpg   unsure -> NOT used until moved into ok/
    ok/<form>/<id>.jpg       a person's answer;  ok/_reject/ = not one of the 7 forms
  data/raw/detector_sources/pseudo_forms/  YOLO export (train only) = source "pseudo_forms"

  python pipeline/tools/prelabel_forms.py                  # run both models, sort crops
  python pipeline/tools/prelabel_forms.py --limit 200      # quick test
  (move crops between folders)
  python pipeline/tools/prelabel_forms.py --apply-review   # read the folders, rewrite pseudo_forms
  python pipeline/tools/fetch_detector_datasets.py --build-only   # put pseudo_forms into forms7

Run it after fetch_detector_datasets.py (it reads data/detector/coral1 for the splits).
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from common.config import PROJECT_ROOT, load_params  # noqa: E402
import fetch_detector_datasets as fdd  # noqa: E402


# ----------------------------------------------------------------------------- helpers
def iou(a, b) -> float:
    """IoU of two (cx, cy, w, h) boxes in normalised coordinates."""
    ax0, ay0, ax1, ay1 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx0, by0, bx1, by1 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    iw, ih = max(0.0, min(ax1, bx1) - max(ax0, bx0)), max(0.0, min(ay1, by1) - max(ay0, by0))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def crop(img: np.ndarray, box, pad: float) -> np.ndarray:
    h, w = img.shape[:2]
    cx, cy, bw, bh = box
    bw, bh = bw * (1 + pad), bh * (1 + pad)
    x0, x1 = int(max(0, (cx - bw / 2) * w)), int(min(w, (cx + bw / 2) * w))
    y0, y1 = int(max(0, (cy - bh / 2) * h)), int(min(h, (cy + bh / 2) * h))
    return img[y0:y1, x0:x1]


def imread(p: Path) -> np.ndarray | None:
    return cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)


def link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


# ----------------------------------------------------------------------------- collect
def collect(det_cfg: dict, sources: list[str], splits: set[str], limit: int | None,
            not_forms7: set[str]) -> list[dict]:
    """Photos (in `splits`) that have at least one coral box without a growth form.

    Photos holding a class that is none of the 7 forms (foliose, encrusting, Montipora ...)
    are skipped: forcing such a colony into one of the 7 forms would teach a wrong label."""
    raw = PROJECT_ROOT / det_cfg["raw"]
    built = {}  # "<source>__<stem>" -> split, from the coral1 build
    c1 = PROJECT_ROOT / det_cfg["out"] / "coral1" / "images"
    for sd in c1.iterdir() if c1.is_dir() else []:
        for f in sd.iterdir():
            built[f.stem] = sd.name
    if not built:
        sys.exit("data/detector/coral1 is empty: run fetch_detector_datasets.py first")

    rf = det_cfg.get("roboflow", {})
    recs = []
    for name in sources:
        src = rf.get(name)
        root = raw / name
        if not src or src.get("partial") or not fdd.is_ready(root):
            continue
        cmap = fdd.parse_map(src["map"])
        items = (fdd.read_masks(name, root, cmap, src.get("min_area", 0.002))
                 if src.get("format") == "mask" else fdd.read_roboflow(name, root, cmap))
        n = skipped = 0
        for _, img, raw_boxes in items:
            split = built.get(f"{name}__{img.stem}")
            if split not in splits:
                continue
            if any(c in not_forms7 for c, *_ in raw_boxes):
                skipped += 1
                continue
            known, unknown = [], []
            for c, *b in raw_boxes:
                if c not in cmap:
                    continue
                f7, _, cor = cmap[c]
                if f7:
                    known.append((f7, tuple(b)))
                elif cor:
                    unknown.append(tuple(b))
            if unknown:
                recs.append({"source": name, "img": img, "known": known, "unknown": unknown})
                n += 1
        print(f"  [{name}] {n} photos with unlabelled forms ({skipped} skipped: non-forms7 class)", flush=True)
    if limit:
        import random
        random.Random(0).shuffle(recs)
        recs = recs[:limit]
    return recs


# ----------------------------------------------------------------------------- models
def run_yolo(recs: list[dict], cfg: dict, device) -> None:
    from ultralytics import YOLO
    model = YOLO(str(PROJECT_ROOT / cfg["yolo_model"]))
    to_form = {int(k): v for k, v in model.names.items()}
    to_form = {k: cfg["yolo_classes"].get(v, v.lower()) for k, v in to_form.items()}
    bs = cfg.get("batch", 32)
    for i in range(0, len(recs), bs):
        chunk = recs[i:i + bs]
        res = model.predict([str(r["img"]) for r in chunk], conf=cfg["yolo_conf"], imgsz=cfg["imgsz"],
                            device=device, half=device != "cpu", verbose=False)
        for r, out in zip(chunk, res):
            preds = [(to_form[int(c)], float(p), tuple(map(float, xywhn)))
                     for c, p, xywhn in zip(out.boxes.cls, out.boxes.conf, out.boxes.xywhn)]
            r["yolo"] = []
            for b in r["unknown"]:
                best = max(((iou(b, pb), p, f) for f, p, pb in preds), default=(0.0, 0.0, None))
                r["yolo"].append((best[2], best[1]) if best[0] >= cfg["iou_match"] else (None, 0.0))
        if (i // bs) % 20 == 0:
            print(f"    yolo {min(i + bs, len(recs))}/{len(recs)}", flush=True)


def run_clip(recs: list[dict], cfg: dict, forms: list[str], device) -> None:
    import open_clip
    import torch
    from PIL import Image
    dev = "cuda" if device != "cpu" and torch.cuda.is_available() else "cpu"
    model, _, preprocess = open_clip.create_model_and_transforms(cfg["clip_model"])
    tok = open_clip.get_tokenizer(cfg["clip_model"])
    model = model.to(dev).eval()
    with torch.no_grad():
        txt = []
        for f in forms:
            e = model.encode_text(tok(cfg["prompts"][f]).to(dev))
            e = e / e.norm(dim=-1, keepdim=True)
            txt.append(e.mean(0))
        txt = torch.stack(txt)
        txt = txt / txt.norm(dim=-1, keepdim=True)

    jobs = [(ri, bi) for ri, r in enumerate(recs) for bi in range(len(r["unknown"]))]
    for r in recs:
        r["clip"] = [(None, 0.0)] * len(r["unknown"])
    bs, cache = cfg.get("batch", 32) * 2, {}
    for i in range(0, len(jobs), bs):
        batch, keep = [], []
        for ri, bi in jobs[i:i + bs]:
            r = recs[ri]
            img = cache.get(ri)
            if img is None:
                cache.clear()
                img = cache[ri] = imread(r["img"])
            if img is None:
                continue
            c = crop(img, r["unknown"][bi], cfg["crop_pad"])
            if min(c.shape[:2]) < cfg["min_px"]:
                continue
            batch.append(preprocess(Image.fromarray(cv2.cvtColor(c, cv2.COLOR_BGR2RGB))))
            keep.append((ri, bi))
        if not batch:
            continue
        with torch.no_grad():
            e = model.encode_image(torch.stack(batch).to(dev))
            e = e / e.norm(dim=-1, keepdim=True)
            prob = (100.0 * e @ txt.T).softmax(-1).cpu().numpy()
        for (ri, bi), p in zip(keep, prob):
            k = int(p.argmax())
            recs[ri]["clip"][bi] = (forms[k], float(p[k]))
        if (i // bs) % 50 == 0:
            print(f"    bioclip {min(i + bs, len(jobs))}/{len(jobs)}", flush=True)


# ----------------------------------------------------------------------------- review folders
#   <review_dir>/auto/<form>/<id>.jpg    both models agree: counted as <form> (if use_auto)
#   <review_dir>/check/<guess>/<id>.jpg  not sure: NOT used until a person moves it to ok/
#   <review_dir>/ok/<form>/<id>.jpg      person's answer (create the folder if needed)
#   <review_dir>/ok/_reject/<id>.jpg     not a colony / none of the 7 forms: photo is dropped
FIELDS = ["id", "source", "image", "cx", "cy", "w", "h", "yolo_form", "yolo_conf",
          "clip_form", "clip_prob", "decision", "form", "crop"]


def human_answers(review: Path, forms: list[str]) -> dict[str, tuple[str, str | None]]:
    """id -> (where, form) from the folder each crop is in now."""
    out = {}
    for p in review.rglob("*.jpg"):
        rel = p.relative_to(review).parts
        if len(rel) != 3:
            continue
        where, folder = rel[0], rel[1]
        form = folder if folder in forms else None
        out[p.stem] = (where, form)
    return out


def write_source(rows: list[dict], out: Path, forms: list[str], use_auto: bool) -> tuple[int, Counter]:
    """YOLO export of the photos whose corals ALL have a form."""
    shutil.rmtree(out, ignore_errors=True)
    (out / "train" / "images").mkdir(parents=True)
    (out / "train" / "labels").mkdir(parents=True)
    (out / "data.yaml").write_text(
        "# written by prelabel_forms.py (AI pre-labels + human review, train only)\n"
        f"names: {forms}\nnc: {len(forms)}\n", encoding="utf-8")
    photos = defaultdict(list)
    for r in rows:
        photos[(r["source"], r["image"])].append(r)
    n, per_form = 0, Counter()
    for (source, image), rs in photos.items():
        ok = all(r["form"] and (r["decision"] in ("known", "human") or (use_auto and r["decision"] == "auto"))
                 for r in rs)
        if not ok:
            continue
        img = PROJECT_ROOT / image
        stem = f"{source}__{img.stem}"
        link(img, out / "train" / "images" / f"{stem}{img.suffix.lower()}")
        (out / "train" / "labels" / f"{stem}.txt").write_text("".join(
            f"{forms.index(r['form'])} {float(r['cx']):.6f} {float(r['cy']):.6f} "
            f"{float(r['w']):.6f} {float(r['h']):.6f}\n" for r in rs))
        per_form.update(r["form"] for r in rs)
        n += 1
    return n, per_form


def read_csv(p: Path) -> list[dict]:
    with open(p, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(p: Path, rows: list[dict]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def report(rows: list[dict], n_photos: int, per_form: Counter, out: Path) -> None:
    dec = Counter(r["decision"] for r in rows if r["decision"] != "known")
    by = defaultdict(Counter)
    for r in rows:
        if r["decision"] != "known":
            by[r["decision"]][r["form"] or r["clip_form"] or r["yolo_form"] or "?"] += 1
    print(f"\nboxes pre-labelled: {dict(dec)}")
    for d in ("auto", "human", "check", "reject"):
        if by[d]:
            print(f"  {d:6s} by form: {dict(by[d])}")
    print(f"photos with every coral labelled -> {out.relative_to(PROJECT_ROOT).as_posix()}: {n_photos}")
    print(f"  boxes in those photos: {dict(per_form)}")


# ----------------------------------------------------------------------------- main
def main() -> None:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--set", action="append", default=[])
    known, _ = pre.parse_known_args()
    params = load_params(overrides=known.set)
    cfg, det = params.section("prelabel_forms"), params.section("detector_datasets")

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", action="append", default=[], help="params override key=value")
    ap.add_argument("--limit", type=int, help="pre-label only N random photos (quick test)")
    ap.add_argument("--device", default=cfg.get("device", 0), help="0 = first GPU, or cpu")
    ap.add_argument("--apply-review", action="store_true",
                    help="read where people moved the crops, update the csv and pseudo_forms (no models)")
    ap.add_argument("--force", action="store_true", help="re-run the models even if ok/ has human answers")
    a = ap.parse_args()

    forms = det["forms7"]
    out = PROJECT_ROOT / det["raw"] / cfg["out_source"]
    review = PROJECT_ROOT / cfg["review_dir"]
    csv_path = PROJECT_ROOT / cfg["csv"]
    use_auto = bool(cfg.get("use_auto", True))

    if a.apply_review:
        rows = read_csv(csv_path)
        ans = human_answers(review, forms)
        for r in rows:
            if r["decision"] == "known":
                continue
            where, form = ans.get(r["id"], ("missing", None))
            if where == "ok":
                r["decision"], r["form"] = ("human", form) if form else ("reject", "")
            elif where == "auto" and form:
                r["decision"], r["form"] = "auto", form
            elif where == "check":
                r["decision"], r["form"] = "check", ""
            else:  # crop deleted
                r["decision"], r["form"] = "reject", ""
        write_csv(csv_path, rows)
        n, per_form = write_source(rows, out, forms, use_auto)
        report(rows, n, per_form, out)
        return

    if (review / "ok").is_dir() and any((review / "ok").rglob("*.jpg")) and not a.force:
        sys.exit(f"{cfg['review_dir']}/ok/ holds human answers; run --apply-review, or --force to start over")

    excl = set(cfg.get("exclude_sources") or [])
    sources = [s for s in (cfg.get("sources") or det["sources"])
               if s not in excl and s not in (cfg["out_source"], "coralscapes")]
    not_forms7 = {str(c).strip().lower() for c in cfg.get("not_forms7") or []}
    print("Collecting boxes without a growth form ...", flush=True)
    recs = collect(det, sources, set(cfg["splits"]), a.limit, not_forms7)
    print(f"  {len(recs)} photos, {sum(len(r['unknown']) for r in recs)} boxes to pre-label", flush=True)
    if not recs:
        return
    print("Old 7-class YOLO ...", flush=True)
    run_yolo(recs, cfg, a.device)
    print("BioCLIP zero-shot ...", flush=True)
    run_clip(recs, cfg, forms, a.device)

    shutil.rmtree(review, ignore_errors=True)
    rows = []
    for r in recs:
        image = r["img"].relative_to(PROJECT_ROOT).as_posix()
        base = {"source": r["source"], "image": image}
        for f, b in r["known"]:
            rows.append({**base, "id": "", "cx": b[0], "cy": b[1], "w": b[2], "h": b[3], "yolo_form": "",
                         "yolo_conf": "", "clip_form": "", "clip_prob": "", "decision": "known",
                         "form": f, "crop": ""})
        img = imread(r["img"])
        for b, (yf, yp), (cf, cp) in zip(r["unknown"], r["yolo"], r["clip"]):
            ok = yf is not None and yf == cf and yp >= cfg["yolo_min"] and cp >= cfg["clip_min"]
            rid = f"b{len(rows):06d}"
            guess = yf if ok else (cf or yf or "unknown")
            crop_path = review / ("auto" if ok else "check") / guess / f"{rid}.jpg"
            if img is not None:
                c = crop(img, b, cfg["crop_pad"])
                if c.size:
                    crop_path.parent.mkdir(parents=True, exist_ok=True)
                    cv2.imencode(".jpg", c)[1].tofile(str(crop_path))
            rows.append({**base, "id": rid, "cx": round(b[0], 6), "cy": round(b[1], 6),
                         "w": round(b[2], 6), "h": round(b[3], 6), "yolo_form": yf or "",
                         "yolo_conf": round(yp, 3), "clip_form": cf or "", "clip_prob": round(cp, 3),
                         "decision": "auto" if ok else "check", "form": yf if ok else "",
                         "crop": crop_path.relative_to(PROJECT_ROOT).as_posix()})
    for f in forms + ["_reject"]:
        (review / "ok" / f).mkdir(parents=True, exist_ok=True)
    write_csv(csv_path, rows)
    n, per_form = write_source(rows, out, forms, use_auto)
    report(rows, n, per_form, out)
    print(f"csv -> {cfg['csv']}   crops -> {cfg['review_dir']}/auto|check/<form>/")


if __name__ == "__main__":
    main()
