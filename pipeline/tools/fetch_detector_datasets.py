"""Build YOLO detection datasets for Model 1 from public coral growth-form datasets.

Three schemes are written side by side (same images, different labels):
  data/detector/binary/   acropora (staghorn + table) vs other_coral     -> Model 1A
  data/detector/forms7/   staghorn, table, brain, massive, mushroom, fan, soft -> Model 1B
  data/detector/coral1/   one class "coral" (every colony), for pre-training the detector
each with images/<split>/, labels/<split>/ (YOLO txt) and data.yaml for Ultralytics.

Sources (all configured in pipeline/params.yaml -> detector_datasets):
  Roboflow Universe (CC BY 4.0, need a free API key: env var ROBOFLOW_API_KEY or a line
    ROBOFLOW_API_KEY=... in <project>/.env):
    lini_forms, coral_life_forms, autocrop_seg, coralzzzz, coral_reef_id, coral_esl
    Exported in "yolov8" format; instance-segmentation polygons are turned into boxes.
  Hugging Face (no key): coralscapes  (Apache-2.0, 5.9 GB, Red Sea, semantic masks;
    each connected blob of a mapped class becomes one box, so touching colonies of the
    same class merge into one box. Off by default: add it to `sources`.)

Class mapping: every source maps its own class names to "<form7>/<binary>";
"-" leaves the object out of that scheme. Unlisted classes are dropped.
Sources marked partial (only some corals labelled per photo) go to forms7 only:
in binary, their unlabelled colonies would be learnt as background.
Roboflow exports hold augmented copies of one photo ("<photo>_jpg.rf.<hash>"), often spread
over train/val/test. All copies of a photo go to ONE split, and with dedupe_copies (default)
only the copy with the least black area (cutouts, rotation corners) is kept.
Sources marked complete_only label every coral, but not always with a growth form or
genus: an image goes to forms7 / binary only if EVERY coral box in it has a class in
that scheme (e.g. a photo with soft coral and "hard_coral" is used in coral1 only).

  python pipeline/tools/fetch_detector_datasets.py                       # default sources
  python pipeline/tools/fetch_detector_datasets.py --source lini_forms --source coralzzzz
  python pipeline/tools/fetch_detector_datasets.py --source coralscapes --set detector_datasets.coralscapes_max_images=200
  python pipeline/tools/fetch_detector_datasets.py --build-only          # re-map without downloading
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
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath

import cv2
import numpy as np
import requests
import yaml

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.config import PROJECT_ROOT, load_params  # noqa: E402

HEADERS = {"User-Agent": "A2CBS-research-client/0.1"}
RF_API = "https://api.roboflow.com"
HF_REPO = "EPFL-ECEO/coralscapes"
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLIT_ALIASES = {"train": "train", "valid": "val", "val": "val", "validation": "val", "test": "test"}


# ----------------------------------------------------------------------------- helpers
def get(url: str, params: dict | None = None, stream: bool = False, retries: int = 5) -> requests.Response:
    """GET with backoff. Never logs the URL: Roboflow keys travel in the query string."""
    for attempt in range(retries):
        try:
            r = requests.get(url, params=params, headers=HEADERS, timeout=300, stream=stream)
            if r.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(f"HTTP {r.status_code}")
            r.raise_for_status()
            return r
        except (requests.HTTPError, requests.ConnectionError, requests.Timeout) as e:
            if attempt == retries - 1:
                raise RuntimeError(f"request failed after {retries} tries: {e}") from None
            time.sleep(2 ** attempt * 3)
    raise RuntimeError("unreachable")


def save_stream(r: requests.Response, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with open(tmp, "wb") as f:
        for chunk in r.iter_content(1 << 20):
            f.write(chunk)
    tmp.replace(dest)


def parse_map(m: dict) -> dict:
    """{'Branching': 'staghorn/acropora'} -> {'branching': ('staghorn', 'acropora', 'coral')}.

    Value = "<form7>/<binary>[/<coral1>]"; "-" leaves the object out of that scheme.
    coral1 (one class "coral", for pre-training) defaults to "coral" when the object is
    a coral in either other scheme; give it explicitly for coral-only sources ("-/-/coral")."""
    out = {}
    for k, v in (m or {}).items():
        parts = [x.strip() for x in str(v).split("/")]
        f7, b = (parts + ["-", "-"])[:2]
        f7, b = (None if f7 == "-" else f7), (None if b == "-" else b)
        c1 = parts[2] if len(parts) > 2 else ("coral" if (f7 or b) else "-")
        out[str(k).strip().lower() if not isinstance(k, int) else k] = (f7, b, None if c1 == "-" else c1)
    return out


# ----------------------------------------------------------------------------- Roboflow
def is_ready(dest: Path) -> bool:
    """An extracted export: YOLO (data.yaml) or semantic masks (_classes.csv in a split folder)."""
    return (dest / "data.yaml").exists() or any(dest.glob("*/_classes.csv"))


def fetch_roboflow(name: str, src: dict, raw: Path, key: str) -> Path:
    """Download the export zip of a Roboflow Universe project (YOLOv8 or semantic masks)."""
    dest = raw / name
    if is_ready(dest):
        print(f"  [{name}] already downloaded", flush=True)
        return dest
    ws, proj = src["project"].split("/")
    version = src.get("version")
    if not version:
        info = get(f"{RF_API}/{ws}/{proj}", params={"api_key": key}).json()
        version = max(int(str(v["id"]).rsplit("/", 1)[-1]) for v in info["versions"])
    print(f"  [{name}] {src['project']} v{version}", flush=True)
    for _ in range(30):  # Roboflow may need to generate the export first
        fmt = "png-mask-semantic" if src.get("format") == "mask" else "yolov8"
        js = get(f"{RF_API}/{ws}/{proj}/{version}/{fmt}", params={"api_key": key}).json()
        link = (js.get("export") or {}).get("link")
        if link:
            break
        time.sleep(10)
    else:
        raise RuntimeError(f"{name}: export not ready")
    z = raw / f"{name}.zip"
    save_stream(get(link, stream=True), z)
    extract_zip(z, dest)
    z.unlink()
    (dest / "_source.json").write_text(json.dumps({"project": src["project"], "version": version}))
    return dest


def extract_zip(z: Path, dest: Path) -> None:
    """Extract an export zip; if everything sits inside one wrapper folder, lift it up."""
    with zipfile.ZipFile(z) as zf:
        members = [m for m in zf.infolist() if not m.is_dir()]
        parts = [PurePosixPath(m.filename).parts for m in members]
        tops = {p[0] for p in parts if len(p) > 1} | {"" for p in parts if len(p) == 1}
        prefix = 1 if len(tops) == 1 and "" not in tops and             next(iter(tops)).lower() not in SPLIT_ALIASES else 0
        for m, p in zip(members, parts):
            if PurePosixPath(m.filename).is_absolute() or ".." in p:  # never trust archive paths
                continue
            p = p[prefix:]
            if not p:
                continue
            target = dest.joinpath(*p)
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(m) as s, open(target, "wb") as d:
                shutil.copyfileobj(s, d)


def use_manual_zip(name: str, raw: Path) -> bool:
    """A zip downloaded by hand from the Roboflow website, saved as <raw>/<name>.zip."""
    z, dest = raw / f"{name}.zip", raw / name
    if is_ready(dest) or not z.exists():
        return is_ready(dest)
    print(f"  [{name}] extracting manual download {z.name}", flush=True)
    extract_zip(z, dest)
    if not is_ready(dest):
        print(f"  [{name}] {z.name} is not a YOLOv8 or Semantic Segmentation Masks export", flush=True)
        return False
    return True


def yolo_line_to_box(parts: list[str]) -> tuple[int, float, float, float, float] | None:
    """'c cx cy w h' (bbox) or 'c x1 y1 x2 y2 ...' (polygon) -> (c, cx, cy, w, h)."""
    if len(parts) < 5:
        return None
    c, vals = int(parts[0]), [float(v) for v in parts[1:]]
    if len(vals) == 4:
        return c, *vals
    xs, ys = vals[0::2], vals[1::2]
    x0, x1, y0, y1 = max(min(xs), 0), min(max(xs), 1), max(min(ys), 0), min(max(ys), 1)
    if x1 <= x0 or y1 <= y0:
        return None
    return c, (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0


def read_masks(name: str, root: Path, cmap: dict, min_area: float):
    """Roboflow "Semantic Segmentation Masks" export: <split>/<img> + <img>_mask.png + _classes.csv.

    Each connected blob of a class becomes one box (touching colonies of one class merge)."""
    for sdir in sorted(p for p in root.iterdir() if p.is_dir()):
        split = SPLIT_ALIASES.get(sdir.name.lower())
        if not split or not (sdir / "_classes.csv").exists():
            continue
        names = {}
        for row in csv.reader((sdir / "_classes.csv").read_text(encoding="utf-8-sig").splitlines()[1:]):
            if len(row) >= 2 and row[0].strip().isdigit():
                names[int(row[0])] = row[1].strip().lower()
        unknown = sorted(set(names.values()) - set(cmap) - {"background", "_background_"})
        if unknown and split == "train":
            print(f"  [{name}] classes not in map (dropped): {unknown}", flush=True)
        for img in sorted(sdir.iterdir()):
            if img.suffix.lower() not in IMG_EXT or img.stem.endswith("_mask"):
                continue
            mp = sdir / f"{img.stem}_mask.png"
            lab = cv2.imdecode(np.fromfile(str(mp), np.uint8), cv2.IMREAD_UNCHANGED) if mp.exists() else None
            if lab is None:
                continue
            if lab.ndim == 3:
                lab = lab[..., 0]
            H, W = lab.shape
            boxes = []
            for v in np.unique(lab):
                cname = names.get(int(v))
                if cname not in cmap:
                    continue
                _, _, st, _ = cv2.connectedComponentsWithStats((lab == v).astype(np.uint8), connectivity=8)
                for x, y, w, h, area in st[1:]:
                    if area >= min_area * H * W:
                        boxes.append((cname, (x + w / 2) / W, (y + h / 2) / H, w / W, h / H))
            yield split, img, boxes


def read_roboflow(name: str, root: Path, cmap: dict):
    """Yield (split, image_path, [(raw_class, cx, cy, w, h), ...]) from a YOLO export."""
    names = yaml.safe_load((root / "data.yaml").read_text(encoding="utf-8"))["names"]
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names)]
    names = [str(n).strip().lower() for n in names]
    unknown = sorted(set(names) - set(cmap))
    if unknown:
        print(f"  [{name}] classes not in map (dropped): {unknown}", flush=True)
    for sdir in sorted(p for p in root.iterdir() if p.is_dir()):
        split = SPLIT_ALIASES.get(sdir.name.lower())
        if not split or not (sdir / "images").is_dir():
            continue
        for img in sorted((sdir / "images").iterdir()):
            if img.suffix.lower() not in IMG_EXT:
                continue
            lab = sdir / "labels" / (img.stem + ".txt")
            boxes = []
            if lab.exists():
                for line in lab.read_text().splitlines():
                    b = yolo_line_to_box(line.split())
                    if b and b[0] < len(names):
                        boxes.append((names[b[0]], *b[1:]))
            yield split, img, boxes


# ----------------------------------------------------------------------------- Coralscapes
def fetch_coralscapes(raw: Path) -> Path:
    dest = raw / "coralscapes"
    files = [f["rfilename"] for f in get(f"https://huggingface.co/api/datasets/{HF_REPO}").json()["siblings"]
             if f["rfilename"].startswith("data/") and f["rfilename"].endswith(".parquet")]
    for f in files:
        d = dest / PurePosixPath(f).name
        if d.exists():
            continue
        print(f"  [coralscapes] {f}", flush=True)
        save_stream(get(f"https://huggingface.co/datasets/{HF_REPO}/resolve/main/{f}", stream=True), d)
    return dest


def read_coralscapes(root: Path, cmap: dict, min_area: float, max_images: int | None):
    """Yield (split, (bytes, ext), boxes): one box per connected blob of each mapped class id."""
    import pyarrow.parquet as pq

    ids = {int(k): v for k, v in cmap.items()}
    n = 0
    for pf in sorted(root.glob("*.parquet")):
        split = SPLIT_ALIASES[pf.name.split("-")[0]]
        f = pq.ParquetFile(pf)
        for rg in range(f.num_row_groups):
            t = f.read_row_group(rg, columns=["image", "label"]).to_pylist()
            for i, row in enumerate(t):
                if max_images and n >= max_images:
                    return
                lab = cv2.imdecode(np.frombuffer(row["label"]["bytes"], np.uint8), cv2.IMREAD_UNCHANGED)
                if lab is None:
                    continue
                if lab.ndim == 3:
                    lab = lab[..., 0]
                H, W = lab.shape
                boxes = []
                for cid in np.unique(lab):
                    if int(cid) not in ids:
                        continue
                    k, _, st, _ = cv2.connectedComponentsWithStats((lab == cid).astype(np.uint8), connectivity=8)
                    for x, y, w, h, area in st[1:]:
                        if area >= min_area * H * W:
                            boxes.append((int(cid), (x + w / 2) / W, (y + h / 2) / H, w / W, h / H))
                ext = PurePosixPath(row["image"].get("path") or "x.jpg").suffix.lower() or ".jpg"
                yield split, (row["image"]["bytes"], ext, f"{pf.stem}_{rg}_{i}"), boxes
                n += 1


# ----------------------------------------------------------------------------- writer
class Writer:
    """Writes one image + label file per scheme. Images are hard-linked when possible."""

    def __init__(self, out: Path, schemes: dict[str, list[str]]):
        self.out, self.schemes = out, schemes
        self.idx = {s: {c: i for i, c in enumerate(cl)} for s, cl in schemes.items()}
        self.stats = {s: defaultdict(Counter) for s in schemes}       # scheme -> split -> class
        self.nimg = {s: Counter() for s in schemes}                     # scheme -> split
        self.by_source = {s: Counter() for s in schemes}
        self.saved: dict[str, Path] = {}                                # in-memory images already written

    def put(self, scheme: str, split: str, stem: str, image, boxes: list, source: str) -> None:
        if not boxes:
            return
        img_dir = self.out / scheme / "images" / split
        lab_dir = self.out / scheme / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lab_dir.mkdir(parents=True, exist_ok=True)
        if isinstance(image, Path):
            dst = img_dir / f"{stem}{image.suffix.lower()}"
            src = image
        else:
            data, ext, _ = image
            dst = img_dir / f"{stem}{ext}"
            src = self.saved.get(stem)
            if src is None and not dst.exists():
                dst.write_bytes(data)          # first scheme: write the bytes once
                self.saved[stem] = dst
        if src is not None and not dst.exists():
            try:
                os.link(src, dst)                  # same file on disk for both schemes
            except OSError:
                shutil.copy2(src, dst)
        lines = [f"{self.idx[scheme][c]} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}" for c, cx, cy, w, h in boxes]
        (lab_dir / f"{stem}.txt").write_text("\n".join(lines) + "\n")
        self.nimg[scheme][split] += 1
        self.by_source[scheme][source] += 1
        for c, *_ in boxes:
            self.stats[scheme][split][c] += 1

    def finish(self) -> dict:
        summary = {}
        for s, classes in self.schemes.items():
            d = self.out / s
            if not d.exists():
                continue
            (d / "data.yaml").write_text(yaml.safe_dump({
                "path": str(d.resolve()).replace("\\", "/"),
                "train": "images/train", "val": "images/val", "test": "images/test",
                "names": dict(enumerate(classes)),
            }, sort_keys=False, allow_unicode=True), encoding="utf-8")
            summary[s] = {"images": dict(self.nimg[s]), "by_source": dict(self.by_source[s]),
                          "boxes": {sp: dict(c) for sp, c in self.stats[s].items()}}
        if summary:
            (self.out / "summary.json").write_text(json.dumps(summary, indent=2))
        return summary


# ----------------------------------------------------------------------------- main
def roboflow_key(env_file: Path) -> tuple[str, str]:
    """Key from env var ROBOFLOW_API_KEY, else from a KEY=VALUE line in env_file.

    Returns (key, where_found). The key itself is never printed."""
    k = os.environ.get("ROBOFLOW_API_KEY", "").strip()
    if k:
        return k, "environment variable"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8-sig").splitlines():
            name, sep, val = line.partition("=")
            if sep and name.strip() == "ROBOFLOW_API_KEY":
                val = val.split(" #")[0].strip().strip('"').strip("'")
                if val and not val.startswith("<"):
                    return val, env_file.name
    return "", ""


def write_crops(img: Path, raw_boxes: list, out: Path, stem: str, pad: float, min_px: int = 24) -> Counter:
    """Save every labelled box as <out>/<raw class>/<stem>_<i>.jpg (ImageFolder layout for Model 2)."""
    im = cv2.imdecode(np.fromfile(str(img), np.uint8), cv2.IMREAD_COLOR)
    done = Counter()
    if im is None:
        return done
    H, W = im.shape[:2]
    for i, (c, cx, cy, bw, bh) in enumerate(raw_boxes):
        x0, x1 = int((cx - bw / 2 * (1 + pad)) * W), int((cx + bw / 2 * (1 + pad)) * W)
        y0, y1 = int((cy - bh / 2 * (1 + pad)) * H), int((cy + bh / 2 * (1 + pad)) * H)
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
        if x1 - x0 < min_px or y1 - y0 < min_px:
            continue
        d = out / str(c).replace("/", "_")
        d.mkdir(parents=True, exist_ok=True)
        cv2.imencode(".jpg", im[y0:y1, x0:x1])[1].tofile(str(d / f"{stem}_{i}.jpg"))
        done[c] += 1
    return done


# Roboflow names augmented copies of one photo "<photo>_jpg.rf.<hash>" (one hash per copy).
AUG_COPY = re.compile(r"\.rf\.[0-9a-f]{20,}$")


def black_fraction(p: Path) -> float:
    """Pure-black area: cutout squares / rotation corners left by augmentation."""
    im = cv2.imdecode(np.fromfile(str(p), np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        return 1.0
    return float((cv2.resize(im, (160, 160), interpolation=cv2.INTER_NEAREST).max(2) < 10).mean())


def group_copies(items, resplit: bool, rng: random.Random, val: float, test: float, dedupe: bool):
    """Put every copy of one original photo in ONE split (else test photos leak into train).

    Split = the split most copies were in (ties: test, then val), or a random one per photo
    when the source is resplit. With dedupe, keep only the copy with the least black area."""
    groups = defaultdict(list)
    for split, img, boxes in items:
        groups[AUG_COPY.sub("", img.stem)].append((split, img, boxes))
    n_in, n_moved = sum(map(len, groups.values())), 0
    for base in sorted(groups):
        g = groups[base]
        if resplit:
            split = assign_split(None, rng, val, test)
        else:
            sc = Counter(s for s, _, _ in g)
            split = max(("test", "val", "train"), key=lambda s: sc[s]) if sc else None
            n_moved += sum(1 for s, _, _ in g if s != split)
        if dedupe and len(g) > 1:
            g = [min(g, key=lambda x: (black_fraction(x[1]), x[0] != split, x[1].name))]
        for _, img, boxes in g:
            yield split, img, boxes
    group_copies.stats = (n_in, len(groups), n_moved)


def assign_split(src_split: str | None, rng: random.Random, val: float, test: float) -> str:
    if src_split:
        return src_split
    r = rng.random()
    return "test" if r < test else "val" if r < test + val else "train"


def main() -> None:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--set", action="append", default=[])
    known, _ = pre.parse_known_args()
    cfg = load_params(overrides=known.set).section("detector_datasets")
    rf_cfg = cfg.get("roboflow", {})

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", action="append", default=[], help="params override key=value")
    ap.add_argument("--source", action="append", choices=list(rf_cfg) + ["coralscapes"],
                    help="repeatable; default = detector_datasets.sources")
    ap.add_argument("--build-only", action="store_true", help="skip downloads; rebuild from raw files")
    ap.add_argument("--keep-old", action="store_true", help="do not wipe data/detector/<scheme> first")
    a = ap.parse_args()

    sources = a.source or cfg["sources"]
    raw, out = PROJECT_ROOT / cfg["raw"], PROJECT_ROOT / cfg["out"]
    schemes = {"forms7": list(cfg["forms7"]), "binary": list(cfg["binary"]),
               "coral1": list(cfg.get("coral1", ["coral"]))}
    rng = random.Random(cfg.get("seed", 42))
    key, key_src = roboflow_key(PROJECT_ROOT / ".env")

    # 1) download --------------------------------------------------------------------------
    if not a.build_only:
        if any(s != "coralscapes" for s in sources):
            print(f"Roboflow API key: {'found in ' + key_src if key else 'NOT found'}", flush=True)
        for name in sources:
            if name == "coralscapes":
                fetch_coralscapes(raw)
            elif rf_cfg[name].get("project") == "local" or is_ready(raw / name):
                continue  # written by another tool, or already extracted
            elif use_manual_zip(name, raw):
                continue
            elif not key:
                print(f"  [{name}] skipped: no key in .env and no {name}.zip in {raw.as_posix()}/")
            else:
                fetch_roboflow(name, rf_cfg[name], raw, key)

    # 2) build -----------------------------------------------------------------------------
    if not a.keep_old:
        for s in schemes:
            shutil.rmtree(out / s, ignore_errors=True)
    w = Writer(out, schemes)
    for name in sources:
        if name == "coralscapes":
            root = raw / "coralscapes"
            if not any(root.glob("*.parquet")):
                print("  [coralscapes] no parquet files; skipped")
                continue
            cmap = {int(k): v for k, v in parse_map(cfg["coralscapes_map"]).items()}
            items = read_coralscapes(root, cfg["coralscapes_map"], cfg.get("coralscapes_min_area", 0.002),
                                     cfg.get("coralscapes_max_images"))
            partial, resplit, crop_to = False, False, None
            complete_only = bool(cfg.get("coralscapes_complete_only", True))  # every pixel is labelled
        else:
            root = raw / name
            if not is_ready(root):
                continue
            cmap = parse_map(rf_cfg[name]["map"])
            if rf_cfg[name].get("format") == "mask":
                items = read_masks(name, root, cmap, rf_cfg[name].get("min_area", 0.002))
            else:
                items = read_roboflow(name, root, cmap)
            partial = bool(rf_cfg[name].get("partial"))
            complete_only = bool(rf_cfg[name].get("complete_only"))
            resplit = bool(rf_cfg[name].get("resplit"))  # source has one split only: split it again
            crop_to = rf_cfg[name].get("crop_to")
            items = list(group_copies(items, resplit, rng, cfg["val_frac"], cfg["test_frac"],
                                      bool(cfg.get("dedupe_copies", True))))
            n_in, n_orig, n_moved = group_copies.stats
            if n_in != n_orig or n_moved:
                print(f"  [{name}] {n_in} files = {n_orig} original photos; "
                      f"{n_moved} copies moved to their photo's split"
                      f"{'; extra copies dropped' if cfg.get('dedupe_copies', True) else ''}", flush=True)
            resplit = False  # splits are decided per photo above
            if crop_to and not a.keep_old:
                shutil.rmtree(PROJECT_ROOT / crop_to, ignore_errors=True)
        n, crops = 0, Counter()
        for split, img, raw_boxes in items:
            split = assign_split(None if resplit else split, rng, cfg["val_frac"], cfg["test_frac"])
            stem = f"{name}__{img.stem if isinstance(img, Path) else img[2]}"
            boxes = [(cmap[c], *b) for c, *b in raw_boxes if c in cmap]
            f7 = [(m[0], *b) for m, *b in boxes if m[0]]
            bn = [(m[1], *b) for m, *b in boxes if m[1]]
            c1 = [(m[2], *b) for m, *b in boxes if m[2]]
            if complete_only:  # a coral without a label in a scheme would become "background" there
                if len(f7) < len(c1):
                    f7 = []
                if len(bn) < len(c1):
                    bn = []
            w.put("forms7", split, stem, img, f7, name)
            if not partial:  # unlabelled colonies would become "background"
                w.put("binary", split, stem, img, bn, name)
                w.put("coral1", split, stem, img, c1, name)
            if crop_to and isinstance(img, Path):
                crops.update(write_crops(img, raw_boxes, PROJECT_ROOT / crop_to / split, stem,
                                         rf_cfg[name].get("crop_pad", 0.1)))
            n += 1
        print(f"  [{name}] {n} images read{' (partial: forms7 only)' if partial else ''}", flush=True)
        if crops:
            print(f"  [{name}] crops -> {crop_to}: {dict(crops)}", flush=True)

    # 3) report ----------------------------------------------------------------------------
    summary = w.finish()
    for s, d in summary.items():
        print(f"\n== {s}  ({(out / s / 'data.yaml').as_posix()})")
        print("   images:", d["images"], " by source:", d["by_source"])
        tot = Counter()
        for c in d["boxes"].values():
            tot.update(c)
        print("   boxes:", {c: tot.get(c, 0) for c in schemes[s]})
    if not summary:
        print("Nothing built. Download sources first (needs ROBOFLOW_API_KEY for Roboflow ones).")


if __name__ == "__main__":
    main()
