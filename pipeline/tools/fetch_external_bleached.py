"""Download *bleached* coral images from public datasets to add G3-G4 candidates.

Sources (Hugging Face, no login needed):
  kaggle_flickr  aneeshd27/Corals-Classification
                 mirror of Kaggle "Healthy and Bleached Corals Image Classification"
                 (923 Flickr photos, healthy / bleached). Copyright of each photo varies (Flickr).
  noaa_pifsc     De129472/NOAA-PIFSC-ESD-CORAL-Bleaching-Dataset
                 NOAA PIFSC ESD, public domain. 224x224 point patches (NOT whole colonies),
                 classes CORAL / CORAL_BL. Only CORAL_BL is downloaded.

Only the "bleached" class is kept. These datasets say only "bleached / healthy", not
how much of the colony is bleached, so the `grade` column is left EMPTY for an expert
to fill in (G0-G4). To help review, each image gets a *whiteness* score (fraction of
bright, unsaturated pixels: HSV V >= v_min, S <= s_max) and the CSV is sorted by it.
The score is only a sorting aid: water and background dilute it (a fully bleached
branching colony in blue water can score ~0.02), so it must not be turned into a grade.

Output:
  data/raw/external/<source>/bleached/...           images (only the bleached class)
  data/labels/external_bleached_candidates.csv      path, grade (empty), white_fraction,
                                                    source, source_label, licence, annotator

Defaults come from pipeline/params.yaml -> external_bleached; flags override them.

  python pipeline/tools/fetch_external_bleached.py                      # all sources
  python pipeline/tools/fetch_external_bleached.py --source noaa_pifsc
  python pipeline/tools/fetch_external_bleached.py --score-only         # re-score, no download
"""
from __future__ import annotations

import argparse
import csv
import re
import shutil
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from urllib.parse import quote

import cv2
import numpy as np
import requests

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.config import PROJECT_ROOT, load_params  # noqa: E402

HF = "https://huggingface.co"
HEADERS = {"User-Agent": "A2CBS-research-client/0.1"}
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

SOURCES = {
    "kaggle_flickr": {
        "repo": "aneeshd27/Corals-Classification",
        "kind": "zips",
        "licence": "Flickr photos, copyright varies (Kaggle dataset, HF tag ODbL)",
    },
    "noaa_pifsc": {
        "repo": "De129472/NOAA-PIFSC-ESD-CORAL-Bleaching-Dataset",
        "kind": "files",
        "keep_dir": "CORAL_BL",
        "licence": "Public domain (NOAA PIFSC ESD)",
    },
}


# ----------------------------------------------------------------------------- HTTP
def get(url: str, retries: int = 5, stream: bool = False) -> requests.Response:
    """GET with backoff on 429/5xx (Hugging Face rate-limits anonymous downloads)."""
    for attempt in range(retries):
        try:
            r = requests.get(url, headers=HEADERS, timeout=120, stream=stream)
            if r.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(f"HTTP {r.status_code}")
            r.raise_for_status()
            return r
        except (requests.HTTPError, requests.ConnectionError, requests.Timeout) as e:
            if attempt == retries - 1:
                raise
            wait = 2 ** attempt * 3
            print(f"  retry in {wait}s ({e})", flush=True)
            time.sleep(wait)
    raise RuntimeError("unreachable")


def list_files(repo: str) -> list[dict]:
    return get(f"{HF}/api/datasets/{repo}?blobs=true").json()["siblings"]


def resolve_url(repo: str, path: str) -> str:
    return f"{HF}/datasets/{repo}/resolve/main/{quote(path)}"


def save(url: str, dest: Path) -> bool:
    """Download to dest (via .part). Returns False if it already existed."""
    if dest.exists() and dest.stat().st_size > 0:
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with get(url, stream=True) as r, open(tmp, "wb") as f:
        for chunk in r.iter_content(1 << 20):
            f.write(chunk)
    tmp.replace(dest)
    return True


# ----------------------------------------------------------------------------- sources
def is_bleached(path: str) -> bool:
    """Class from folder/file name: 'bleached' but not 'unbleached'/'healthy'."""
    p = path.lower()
    return "bleach" in p and "unbleach" not in p and "healthy" not in p


# The Kaggle zips hold augmented copies named <flickr id>_0_1234[_0_5678...].jpg next to
# (or instead of) the original; the same photo also appears in Training/Validation/Testing.
AUG_SUFFIX = re.compile(r"(_\d_\d{4})+$")


def fetch_zips(name: str, src: dict, out: Path) -> None:
    """Download every zip, keep ONE image per original photo of the 'bleached' class."""
    zdir = out / "_zips"
    picked: dict[str, tuple[Path, str]] = {}   # base photo id -> (zip, member)
    for f in list_files(src["repo"]):
        if not f["rfilename"].lower().endswith(".zip"):
            continue
        z = zdir / PurePosixPath(f["rfilename"]).name
        print(f"  [{name}] {f['rfilename']} ({(f.get('size') or 0) / 1e6:.0f} MB)", flush=True)
        save(resolve_url(src["repo"], f["rfilename"]), z)
        with zipfile.ZipFile(z) as zf:
            for m in zf.infolist():
                mp = PurePosixPath(m.filename)
                if m.is_dir() or mp.suffix.lower() not in IMG_EXT or not is_bleached(m.filename):
                    continue
                base = AUG_SUFFIX.sub("", mp.stem)
                is_orig = base == mp.stem
                prev = picked.get(base)
                # prefer the un-augmented original; otherwise the shortest (least augmented) name
                if prev is None or (is_orig and AUG_SUFFIX.search(PurePosixPath(prev[1]).stem)) \
                        or (not is_orig and len(m.filename) < len(prev[1])
                            and AUG_SUFFIX.search(PurePosixPath(prev[1]).stem)):
                    picked[base] = (z, m.filename)
    for base, (z, member) in picked.items():
        # Flatten to bleached/<base>.<ext>; never trust paths inside the archive.
        dest = out / "bleached" / f"{base}{PurePosixPath(member).suffix.lower()}"
        if not dest.exists():
            with zipfile.ZipFile(z) as zf, zf.open(member) as s, open(dest, "wb") as d:
                shutil.copyfileobj(s, d)
    print(f"    kept {len(picked)} unique bleached photos (augmented copies skipped)", flush=True)


def fetch_files(name: str, src: dict, out: Path, workers: int) -> None:
    """Download individual files under the bleached folder (all splits)."""
    files = [f["rfilename"] for f in list_files(src["repo"])
             if PurePosixPath(f["rfilename"]).parent.name == src["keep_dir"]
             and PurePosixPath(f["rfilename"]).suffix.lower() in IMG_EXT]
    print(f"  [{name}] {len(files)} files in {src['keep_dir']}/", flush=True)
    done = 0

    def one(path: str) -> None:
        split = PurePosixPath(path).parts[0]
        save(resolve_url(src["repo"], path), out / "bleached" / f"{split}_{PurePosixPath(path).name}")

    with ThreadPoolExecutor(workers) as ex:
        for _ in ex.map(one, files):
            done += 1
            if done % 500 == 0:
                print(f"    {done}/{len(files)}", flush=True)


# ----------------------------------------------------------------------------- scoring
def white_fraction(path: Path, v_min: int, s_max: int, max_side: int = 512) -> float | None:
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return None
    h, w = img.shape[:2]
    if max(h, w) > max_side:
        k = max_side / max(h, w)
        img = cv2.resize(img, (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    white = (hsv[..., 2] >= v_min) & (hsv[..., 1] <= s_max)
    return float(white.mean())


# ----------------------------------------------------------------------------- main
def main() -> None:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--set", action="append", default=[])
    known, _ = pre.parse_known_args()
    cfg = load_params(overrides=known.set).section("external_bleached")

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", action="append", default=[], help="params override key=value")
    ap.add_argument("--source", action="append", choices=list(SOURCES), help="repeatable; default from params")
    ap.add_argument("--out", default=cfg.get("out", "data/raw/external"))
    ap.add_argument("--labels-out", default=cfg.get("labels_out", "data/labels/external_bleached_candidates.csv"))
    ap.add_argument("--v-min", type=int, default=cfg.get("v_min", 170), help="HSV V (0-255) to count as bright")
    ap.add_argument("--s-max", type=int, default=cfg.get("s_max", 60), help="HSV S (0-255) to count as unsaturated")
    ap.add_argument("--workers", type=int, default=cfg.get("workers", 6))
    ap.add_argument("--score-only", action="store_true", help="skip downloads, only (re)score images on disk")
    a = ap.parse_args()

    sources = a.source or cfg.get("sources") or list(SOURCES)
    out_root = PROJECT_ROOT / a.out

    if not a.score_only:
        for name in sources:
            src, out = SOURCES[name], out_root / name
            (out / "bleached").mkdir(parents=True, exist_ok=True)
            print(f"Downloading {name} ...", flush=True)
            if src["kind"] == "zips":
                fetch_zips(name, src, out)
            else:
                fetch_files(name, src, out, a.workers)

    rows, bad = [], 0
    for name in sources:
        for p in sorted((out_root / name / "bleached").glob("*")):
            if p.suffix.lower() not in IMG_EXT:
                continue
            wf = white_fraction(p, a.v_min, a.s_max)
            if wf is None:
                bad += 1
                continue
            rows.append({
                "path": p.relative_to(PROJECT_ROOT).as_posix(),
                "grade": "",   # expert fills G0-G4; the source only says "bleached"
                "white_fraction": round(wf, 4),
                "source": name,
                "source_label": "bleached",
                "licence": SOURCES[name]["licence"],
                "annotator": "external_unverified",
            })
    rows.sort(key=lambda r: -r["white_fraction"])  # strongest candidates first

    lab = PROJECT_ROOT / a.labels_out
    lab.parent.mkdir(parents=True, exist_ok=True)
    with open(lab, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["path"])
        w.writeheader()
        w.writerows(rows)

    print(f"\n{len(rows)} bleached images scored ({bad} unreadable) -> {lab.relative_to(PROJECT_ROOT)}")
    for name in sources:
        wf = np.array([r["white_fraction"] for r in rows if r["source"] == name] or [0.0])
        print(f"  {name:14s} n={int((wf.size if rows else 0)):5d}  white_fraction median={np.median(wf):.3f}"
              f"  p90={np.percentile(wf, 90):.3f}")


if __name__ == "__main__":
    main()
