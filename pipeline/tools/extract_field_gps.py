"""Extract Latitude/Longitude from PANGAEA `metadata.tab` and map to field images.

Outputs (default inside `data/raw/field/`):
  field_sites.csv        1 row per site/event (unique lat/lon, depth, image count)
  field_images_gps.csv   1 row per image with relative path, site, survey, date, lat/lon

Example:
  python pipeline/tools/extract_field_gps.py
  python pipeline/tools/extract_field_gps.py --field-dir data/raw/field
"""
from __future__ import annotations

import argparse
import csv
import io
import sys
from collections import Counter
from pathlib import Path

try:
    if __package__ in (None, ""):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from common.config import PROJECT_ROOT  # noqa: E402
except Exception:
    PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_FIELD_DIR = PROJECT_ROOT / "data" / "raw" / "field"
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def strip_pangaea_header(text: str) -> str:
    lines = text.lstrip("\ufeff").splitlines()
    in_comment = False
    out: list[str] = []
    for line in lines:
        s = line.strip()
        if not in_comment and s.startswith("/*"):
            if "*/" not in s[2:]:
                in_comment = True
            continue
        if in_comment:
            if "*/" in s:
                in_comment = False
            continue
        if s:
            out.append(line)
    return "\n".join(out)


def load_pangaea_coords(tab_path: Path) -> tuple[dict[str, dict[str, str]], dict[tuple[str, str], dict[str, str]]]:
    """Return (by_site, by_site_file) lookup dicts from metadata.tab."""
    text = tab_path.read_text(encoding="utf-8-sig")
    body = strip_pangaea_header(text)
    by_site: dict[str, dict[str, str]] = {}
    by_site_file: dict[tuple[str, str], dict[str, str]] = {}

    for row in csv.DictReader(io.StringIO(body), delimiter="\t"):
        site = (row.get("Event") or "").strip()
        if not site:
            continue
        date_time = (row.get("Date/Time") or "").strip()
        lat = (row.get("Latitude") or "").strip()
        lon = (row.get("Longitude") or "").strip()
        elev = (row.get("Elevation [m]") or "").strip()
        file_name = (row.get("File name") or "").strip()

        depth_m = ""
        if elev:
            try:
                depth_m = f"{abs(float(elev)):g}"
            except ValueError:
                pass

        info = {
            "site": site,
            "event_date": date_time,
            "latitude": lat,
            "longitude": lon,
            "elevation_m": elev,
            "depth_m": depth_m,
            "file_name": file_name,
            "source": "PANGAEA.831454",
        }
        by_site.setdefault(site, info)
        if file_name:
            by_site_file[(site, file_name)] = info
    return by_site, by_site_file


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Extract Latitude/Longitude from metadata.tab to CSV.")
    parser.add_argument("--field-dir", type=Path, default=DEFAULT_FIELD_DIR)
    parser.add_argument("--tab", type=Path, default=None, help="Path to metadata.tab (default: <field-dir>/metadata.tab)")
    args = parser.parse_args(argv)

    field_dir = args.field_dir.resolve()
    tab_path = args.tab.resolve() if args.tab else field_dir / "metadata.tab"
    if not tab_path.is_file():
        print(f"ERROR: metadata.tab not found at {tab_path}", file=sys.stderr)
        return 2

    by_site, by_site_file = load_pangaea_coords(tab_path)

    image_rows: list[dict[str, str]] = []
    counts: Counter[str] = Counter()

    for img_path in sorted(p for p in field_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXT):
        rel = img_path.relative_to(field_dir)
        parts = rel.parts
        site = parts[0] if len(parts) > 1 else ""
        survey = parts[1] if len(parts) > 2 else ""
        counts[site] += 1

        meta = None
        if site and survey:
            # survey folder is typically "<YYYY-MM>_<FileName>", e.g. "2010-05_B1_BW"
            for (s, fname), info in by_site_file.items():
                if s == site and (survey == fname or survey.endswith(f"_{fname}")):
                    meta = info
                    break
        if meta is None and site in by_site:
            meta = by_site[site]

        if meta is not None:
            image_rows.append(
                {
                    "image": rel.as_posix(),
                    "site": site,
                    "survey": survey,
                    "event_date": meta["event_date"],
                    "latitude": meta["latitude"],
                    "longitude": meta["longitude"],
                    "depth_m": meta["depth_m"],
                    "elevation_m": meta["elevation_m"],
                    "source": meta["source"],
                    "coord_level": "site",
                }
            )
        else:
            image_rows.append(
                {
                    "image": rel.as_posix(),
                    "site": site,
                    "survey": survey,
                    "event_date": "",
                    "latitude": "",
                    "longitude": "",
                    "depth_m": "",
                    "elevation_m": "",
                    "source": "local",
                    "coord_level": "none",
                }
            )

    all_sites = sorted(set(by_site.keys()) | set(counts.keys()))
    site_rows: list[dict[str, str]] = []
    for site in all_sites:
        if not site:
            continue
        info = by_site.get(site)
        site_rows.append(
            {
                "site": site,
                "latitude": info["latitude"] if info else "",
                "longitude": info["longitude"] if info else "",
                "depth_m": info["depth_m"] if info else "",
                "elevation_m": info["elevation_m"] if info else "",
                "source": info["source"] if info else "local",
                "image_count": str(counts.get(site, 0)),
            }
        )

    sites_csv = field_dir / "field_sites.csv"
    with open(sites_csv, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["site", "latitude", "longitude", "depth_m", "elevation_m", "source", "image_count"])
        w.writeheader()
        w.writerows(site_rows)

    images_csv = field_dir / "field_images_gps.csv"
    with open(images_csv, "w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(
            fh,
            fieldnames=["image", "site", "survey", "event_date", "latitude", "longitude", "depth_m", "elevation_m", "source", "coord_level"],
        )
        w.writeheader()
        w.writerows(image_rows)

    with_gps = sum(1 for r in image_rows if r["latitude"] and r["longitude"])
    print(f"Wrote {sites_csv} ({len(site_rows)} sites)")
    print(f"Wrote {images_csv} ({len(image_rows)} images; {with_gps} with site GPS, {len(image_rows) - with_gps} without)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
