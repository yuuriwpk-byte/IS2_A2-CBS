"""Download coral photos + CoralWatch colour scores from BioCollect (CoralWatch hub).

Source: https://biocollect.ala.org.au/coralwatch/bioActivity/allRecords  (public JSON API)
  /ws/bioactivity/search?hub=coralwatch&fq=surveyImage:true   -> surveys that have photos
  /ws/activity/<activityId>                                   -> coral observations + photos

Each coral observation has a photo ("speciesPhoto") and CoralWatch Coral Health Chart
scores: lightest / darkest colour code (e.g. "D2", "E4": letter = hue, number 1-6 =
brightness, 1 = white/bleached, 6 = dark/healthy) and the average of the two numbers.

Output (default data/raw/coralwatch/ = Step 01 input folder):
  images/<documentId>.jpg               one file per photo (deduplicated)
  coralwatch_observations.csv           one row per (coral observation, photo): scores + licence
  coralwatch_survey_photos.csv          --survey-photos: whole-scene photos (no per-coral score)
  api_cache/<activityId>.json           cached API responses -> re-runs resume without re-fetching
  data/labels/coralwatch_provisional_labels.csv   path, grade, annotator (Step 03 format,
                                        kept apart from labels.csv because it is NOT expert-checked)

The CoralWatch score is NOT the same scale as A2-CBS G0-G4 (percent of colony bleached).
`provisional_grade` maps the average score to G0-G4 with --thresholds; treat it as a
starting point for expert labelling, not as ground truth.

Defaults come from pipeline/params.yaml -> coralwatch_fetch; command-line flags override them.

  python pipeline/tools/fetch_coralwatch.py --dry-run                     # count only
  python pipeline/tools/fetch_coralwatch.py --country Thailand --coral-type "Branching corals"
  python pipeline/tools/fetch_coralwatch.py --species Acropora --max-surveys 50
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from pathlib import Path
from urllib.parse import quote, unquote, urlparse

import requests

# --- allow "python pipeline/tools/fetch_coralwatch.py" (adds pipeline/ to sys.path)
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.config import PROJECT_ROOT, load_params

BASE = "https://biocollect.ala.org.au"
SEARCH = f"{BASE}/ws/bioactivity/search"
ACTIVITY = f"{BASE}/ws/activity/{{}}"
HEADERS = {"User-Agent": "A2CBS-research-client/0.1 (coral bleaching dataset builder)",
           "Accept": "application/json"}

OBS_FIELDS = [
    "image", "activity_id", "sample_id", "photo_index", "event_date", "country", "site", "latitude",
    "longitude", "depth_m", "water_temp_c", "light_condition", "activity", "type_of_coral",
    "species", "cw_lightest", "cw_darkest", "cw_average", "cw_lightest_score", "cw_darkest_score",
    "provisional_grade", "licence", "recorded_by", "group_name", "image_url", "record_url",
]
SURVEY_FIELDS = ["image", "activity_id", "event_date", "country", "site", "latitude", "longitude",
                 "licence", "recorded_by", "image_url", "record_url"]


# ---------------------------------------------------------------- http
class Client:
    def __init__(self, delay: float, retries: int = 4, timeout: int = 60):
        self.s = requests.Session()
        self.s.headers.update(HEADERS)
        self.delay, self.retries, self.timeout = delay, retries, timeout
        self._last = 0.0

    def get(self, url: str, **kw) -> requests.Response:
        for attempt in range(self.retries + 1):
            wait = self.delay - (time.time() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.time()
            try:
                r = self.s.get(url, timeout=self.timeout, **kw)
                if r.status_code in (429, 500, 502, 503, 504):
                    raise requests.HTTPError(f"{r.status_code}", response=r)
                r.raise_for_status()
                return r
            except (requests.ConnectionError, requests.Timeout, requests.HTTPError) as exc:
                code = getattr(getattr(exc, "response", None), "status_code", None)
                if attempt == self.retries or (code and code < 500 and code != 429):
                    raise
                time.sleep(min(60, 2 ** attempt * 3))
        raise RuntimeError("unreachable")


# ---------------------------------------------------------------- search
def search_ids(c: Client, countries: list[str], years: list[str], page: int, max_surveys: int | None,
               with_photos: bool = True) -> tuple[int, list[dict]]:
    fq = (["surveyImage:true"] if with_photos else []) + [f"countries:{x}" for x in countries] \
        + [f"surveyYearFacet:{y}" for y in years]
    out: list[dict] = []
    total, offset = None, 0
    while True:
        params = [("hub", "coralwatch"), ("view", "allrecords"), ("max", page), ("offset", offset),
                  ("sort", "eventDate"), ("order", "desc")] + [("fq", f) for f in fq]
        d = c.get(SEARCH, params=params).json()
        total = d.get("total", 0) if total is None else total
        acts = d.get("activities", [])
        out += [{"activityId": a["activityId"], "site": a.get("siteNameFacet") or ""} for a in acts]
        offset += len(acts)
        if not acts or offset >= total or (max_surveys and len(out) >= max_surveys):
            break
    return total, out[:max_surveys] if max_surveys else out


def fetch_activity(c: Client, aid: str, raw_dir: Path) -> dict | None:
    cache = raw_dir / f"{aid}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    try:
        d = c.get(ACTIVITY.format(aid)).json()
    except requests.HTTPError as exc:
        print(f"  ! {aid}: {exc}", file=sys.stderr)
        return None
    cache.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
    return d


# ---------------------------------------------------------------- parsing
_CODE = re.compile(r"^\s*([A-Ea-e])\s*([1-6])\s*$")


def code_score(code: str | None) -> int | None:
    m = _CODE.match(code or "")
    return int(m.group(2)) if m else None


def to_float(v) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def provisional_grade(avg: float | None, thresholds: list[float]) -> int | None:
    """avg >= t0 -> G0, >= t1 -> G1, ... else G4 (higher CoralWatch score = healthier)."""
    if avg is None:
        return None
    for g, t in enumerate(thresholds):
        if avg >= t:
            return g
    return len(thresholds)


def photo_url(p: dict) -> str | None:
    return p.get("url") or p.get("identifier")


def image_name(p: dict) -> str:
    ext = Path(unquote(urlparse(photo_url(p) or "").path)).suffix.lower()
    if ext not in (".jpg", ".jpeg", ".png", ".webp", ".heic", ".gif", ".tif", ".tiff"):
        ext = ".jpg"
    key = p.get("documentId") or re.sub(r"[^A-Za-z0-9_-]", "_", p.get("filename", "img"))
    return f"{key}{ext}"


def species_name(sp) -> str:
    if isinstance(sp, dict):
        return sp.get("scientificName") or sp.get("name") or sp.get("commonName") or ""
    return str(sp or "")


def parse(act: dict, aid: str, thresholds: list[float], site: str = "") -> tuple[list[tuple[dict, dict]], list[tuple[dict, dict]]]:
    """-> ([(obs_row, photo)], [(survey_row, photo)])"""
    obs_rows, survey_rows = [], []
    record_url = f"{BASE}/coralwatch/bioActivity/index/{aid}"
    for out in act.get("outputs", []):
        d = out.get("data") or {}
        common = {
            "activity_id": aid,
            "event_date": (d.get("eventDate") or "")[:10],
            "country": d.get("countryOfSurvey", ""),
            "site": site,
            "latitude": d.get("locationLatitude"),
            "longitude": d.get("locationLongitude"),
            "recorded_by": d.get("recordedBy", ""),
            "record_url": record_url,
        }
        for p in d.get("locationPhoto") or []:
            if photo_url(p):
                survey_rows.append(({**{k: common[k] for k in SURVEY_FIELDS if k in common},
                                     "licence": p.get("licence", ""), "image_url": photo_url(p)}, p))
        for obs in d.get("coralObservations") or []:
            photos = [p for p in obs.get("speciesPhoto") or [] if photo_url(p)]
            if not photos:
                continue
            lo, hi = obs.get("colourCodeLightest"), obs.get("colourCodeDarkest")
            lo_s, hi_s = code_score(lo), code_score(hi)
            avg = to_float(obs.get("colourCodeAverage"))
            if avg is None and lo_s is not None and hi_s is not None:
                avg = (lo_s + hi_s) / 2
            for i, p in enumerate(photos):
                obs_rows.append(({
                    **common, "sample_id": obs.get("sampleId", ""), "photo_index": i,
                    "depth_m": d.get("depthInMetres", ""), "water_temp_c": d.get("waterTemperatureInDegreesCelcius", ""),
                    "light_condition": d.get("lightCondition", ""), "activity": d.get("activity", ""),
                    "type_of_coral": obs.get("typeOfCoral", ""), "species": species_name(obs.get("coralSpecies")),
                    "cw_lightest": lo or "", "cw_darkest": hi or "", "cw_average": avg if avg is not None else "",
                    "cw_lightest_score": lo_s if lo_s is not None else "", "cw_darkest_score": hi_s if hi_s is not None else "",
                    "provisional_grade": provisional_grade(avg, thresholds),
                    "licence": p.get("licence", ""), "group_name": d.get("groupName", ""), "image_url": photo_url(p),
                }, p))
    return obs_rows, survey_rows


def download(c: Client, url: str, dest: Path) -> bool:
    if dest.exists() and dest.stat().st_size > 0:
        return True
    # BioCollect file names may contain spaces / non-ASCII; re-quote the path safely
    u = urlparse(url)
    safe = u._replace(path=quote(unquote(u.path), safe="/")).geturl()
    try:
        r = c.get(safe, stream=True)
    except requests.HTTPError as exc:
        print(f"  ! image {url}: {exc}", file=sys.stderr)
        return False
    if not r.headers.get("Content-Type", "").startswith("image/"):
        print(f"  ! not an image ({r.headers.get('Content-Type')}): {url}", file=sys.stderr)
        return False
    tmp = dest.with_suffix(dest.suffix + ".part")
    with open(tmp, "wb") as f:
        for chunk in r.iter_content(1 << 16):
            f.write(chunk)
    tmp.replace(dest)
    return True


# ---------------------------------------------------------------- main
def main() -> None:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--set", action="append", default=[])
    known, _ = pre.parse_known_args()
    params = load_params(overrides=known.set)
    d = params.section("coralwatch_fetch")

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", action="append", default=[], help="params.yaml override, e.g. coralwatch_fetch.delay=1")
    ap.add_argument("--out", default=d.get("out", "data/raw/coralwatch"))
    ap.add_argument("--labels-out", default=d.get("labels_out", "data/labels/coralwatch_provisional_labels.csv"))
    ap.add_argument("--country", action="append", default=None, help="repeatable, e.g. Thailand")
    ap.add_argument("--year", action="append", default=None, help="repeatable, e.g. 2024")
    ap.add_argument("--coral-type", action="append", default=None,
                    help='keep only these types: "Branching corals", "Boulder corals", "Plate corals", "Soft corals"')
    ap.add_argument("--species", default=d.get("species"), help="keep observations whose species contains this text")
    ap.add_argument("--max-surveys", type=int, default=d.get("max_surveys"))
    ap.add_argument("--thresholds", default=",".join(str(t) for t in d.get("thresholds", [4.5, 3.5, 2.5, 1.5])),
                    help="average-score cut-offs for provisional G0,G1,G2,G3 (below last = G4)")
    ap.add_argument("--survey-photos", action="store_true", default=bool(d.get("survey_photos", False)),
                    help="also save whole-scene survey photos")
    ap.add_argument("--delay", type=float, default=float(d.get("delay", 0.5)), help="seconds between requests")
    ap.add_argument("--page-size", type=int, default=int(d.get("page_size", 50)))
    ap.add_argument("--dry-run", action="store_true", help="only count surveys/observations, no image download")
    a = ap.parse_args()
    a.country = a.country if a.country is not None else list(d.get("countries") or [])
    a.year = a.year if a.year is not None else [str(y) for y in d.get("years") or []]
    a.coral_type = a.coral_type if a.coral_type is not None else list(d.get("coral_types") or [])

    thresholds = [float(x) for x in a.thresholds.split(",")]
    out = params.abspath(a.out)
    raw_dir, img_dir = out / "api_cache", out / "images"
    raw_dir.mkdir(parents=True, exist_ok=True)
    img_dir.mkdir(parents=True, exist_ok=True)
    c = Client(a.delay)

    total, ids = search_ids(c, a.country, a.year, a.page_size, a.max_surveys)
    print(f"surveys with photos: {total} matched, processing {len(ids)}")

    obs_out, survey_out, seen_img = [], [], {}
    types = {t.lower() for t in a.coral_type}
    for n, item in enumerate(ids, 1):
        aid = item["activityId"]
        act = fetch_activity(c, aid, raw_dir)
        if not act:
            continue
        obs_rows, survey_rows = parse(act, aid, thresholds, item["site"])
        if types:
            obs_rows = [r for r in obs_rows if r[0]["type_of_coral"].lower() in types]
        if a.species:
            obs_rows = [r for r in obs_rows if a.species.lower() in r[0]["species"].lower()]
        if not a.survey_photos:
            survey_rows = []
        for rows, sink in ((obs_rows, obs_out), (survey_rows, survey_out)):
            for row, photo in rows:
                name = image_name(photo)
                if not a.dry_run:
                    if name not in seen_img:
                        seen_img[name] = download(c, row["image_url"], img_dir / name)
                    if not seen_img[name]:
                        continue
                row["image"] = f"images/{name}"
                sink.append(row)
        if n % 10 == 0 or n == len(ids):
            print(f"  [{n}/{len(ids)}] observations={len(obs_out)} images={sum(seen_img.values())}")

    def write(path: Path, fields: list[str], rows: list[dict]) -> None:
        with open(path, "w", newline="", encoding="utf-8-sig") as f:  # BOM: opens cleanly in Excel (Thai text)
            w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)

    if a.dry_run:
        print(f"dry run: {len(obs_out)} coral observations with photos")
        return
    write(out / "coralwatch_observations.csv", OBS_FIELDS, obs_out)
    if a.survey_photos:
        write(out / "coralwatch_survey_photos.csv", SURVEY_FIELDS, survey_out)

    # Step 03 label format (path relative to project root, grade 0-4, annotator).
    # One label per image: if a photo is shared by several observations, keep the
    # first; drop rows without a score.
    labels_path = params.abspath(a.labels_out)
    labels_path.parent.mkdir(parents=True, exist_ok=True)
    seen_lbl, lbl_rows = set(), []
    for r in obs_out:
        if r["provisional_grade"] is None or r["image"] in seen_lbl:
            continue
        seen_lbl.add(r["image"])
        rel = (out / r["image"]).resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()             if PROJECT_ROOT.resolve() in (out / r["image"]).resolve().parents else str((out / r["image"]).resolve())
        lbl_rows.append({"path": rel, "grade": r["provisional_grade"], "cw_average": r["cw_average"],
                         "annotator": "coralwatch_provisional"})
    write(labels_path, ["path", "grade", "cw_average", "annotator"], lbl_rows)
    dist = {g: sum(1 for r in obs_out if r["provisional_grade"] == g) for g in range(len(thresholds) + 1)}
    print(f"\nsaved {len(obs_out)} observation rows, {sum(seen_img.values())} images -> {out}")
    print("provisional grade counts:", {f"G{g}": n for g, n in dist.items()},
          "| missing score:", sum(1 for r in obs_out if r["provisional_grade"] is None))
    print("Licence: photos are mostly CC-BY 4.0. Keep recorded_by / record_url for attribution.")


if __name__ == "__main__":
    main()
