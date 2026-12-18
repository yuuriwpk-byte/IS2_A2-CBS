"""Download PANGAEA dataset files and organize them into folders by Event.

Supports either:
  1. A PANGAEA dataset URL / DOI (automatically fetches `?format=textfile`), e.g.
     https://doi.pangaea.de/10.1594/PANGAEA.XXXXXX
     10.1594/PANGAEA.XXXXXX
  2. A local `.tab` / `.tsv` file downloaded via PANGAEA's
     "Download dataset as tab-delimited text" button.

Output layout (default: `data/raw/field/`):
  <out>/
    metadata.tab                  # saved copy of the tab-delimited metadata
    manifest.csv                  # event, date_time, file_name, size_kb, url, paths, status
    Bon_West/
      B1_BW.zip                   # (removed if --extract --remove-zip)
      2010-05_B1_BW/...           # (created when --extract is set)
      B3_BW.zip
      ...
    Miang_East/
      ...

Examples:
  # Preview events, file counts, and total size without downloading
  python pipeline/tools/fetch_pangaea.py --url "https://doi.pangaea.de/10.1594/PANGAEA.XXXXXX" --dry-run

  # Download all zip files grouped by Event
  python pipeline/tools/fetch_pangaea.py --url "https://doi.pangaea.de/10.1594/PANGAEA.XXXXXX"

  # Download, extract into <Event>/<Date>_<File>/, and delete the zip afterwards
  python pipeline/tools/fetch_pangaea.py --url "https://doi.pangaea.de/10.1594/PANGAEA.XXXXXX" --extract --remove-zip

  # Use an already-downloaded .tab file and download only selected events
  python pipeline/tools/fetch_pangaea.py --tab dataset.tab --events Bon_West Miang_East
"""
from __future__ import annotations

import argparse
import csv
import io
import re
import shutil
import sys
import threading
import time
import zipfile
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import parse_qsl, urlencode, urljoin, urlparse, urlunparse

import requests

try:
    if __package__ in (None, ""):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from common.config import PROJECT_ROOT  # noqa: E402
except Exception:
    PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_OUT = PROJECT_ROOT / "data" / "raw" / "field"
HEADERS = {"User-Agent": "A2CBS-research-client/0.1 (PANGAEA dataset fetcher)"}
RETRY_STATUS = {408, 429, 500, 502, 503, 504}
INVALID_WIN_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
CHUNK_SIZE = 1024 * 256  # 256 KiB

_PRINT_LOCK = threading.Lock()


def log(msg: str) -> None:
    with _PRINT_LOCK:
        print(msg, flush=True)


def sanitize_name(value: str, fallback: str = "unknown") -> str:
    cleaned = INVALID_WIN_CHARS.sub("_", value.strip()).strip(" .")
    return cleaned or fallback


def format_bytes(num_bytes: float) -> str:
    units = ["B", "KB", "MB", "GB", "TB"]
    size = float(num_bytes)
    for unit in units:
        if size < 1024.0 or unit == units[-1]:
            return f"{size:.2f} {unit}"
        size /= 1024.0
    return f"{size:.2f} TB"


def normalize_pangaea_tab_url(raw: str) -> str:
    raw = raw.strip()
    if re.match(r"^10\.\d{4,9}/", raw):
        raw = f"https://doi.pangaea.de/{raw}"
    elif re.match(r"^PANGAEA\.\d+$", raw, re.IGNORECASE):
        raw = f"https://doi.pangaea.de/10.1594/{raw.upper()}"
    elif not re.match(r"^https?://", raw, re.IGNORECASE):
        raw = f"https://{raw}"

    parsed = urlparse(raw)
    query = dict(parse_qsl(parsed.query, keep_blank_values=True))
    if "pangaea.de" in parsed.netloc.lower() and query.get("format", "").lower() in ("", "html"):
        query["format"] = "textfile"
        parsed = parsed._replace(query=urlencode(query))
    return urlunparse(parsed)


def fetch_text(url: str, retries: int = 5, timeout: int = 60) -> str:
    for attempt in range(retries):
        try:
            resp = requests.get(url, headers=HEADERS, timeout=timeout)
            if resp.status_code in RETRY_STATUS:
                raise requests.HTTPError(f"HTTP {resp.status_code}", response=resp)
            resp.raise_for_status()
            resp.encoding = resp.encoding or "utf-8"
            return resp.text
        except (requests.RequestException,) as exc:
            if attempt == retries - 1:
                raise
            wait = min(30.0, 2.0 * (2**attempt))
            log(f"[retry {attempt + 1}/{retries - 1}] metadata fetch failed ({exc}); waiting {wait:.0f}s")
            time.sleep(wait)
    raise RuntimeError("Unreachable")


@dataclass
class DatasetItem:
    index: int
    event: str
    date_time: str
    file_name: str
    size_kb: float | None
    url: str


def strip_pangaea_comment_header(text: str) -> str:
    lines = text.lstrip("\ufeff").splitlines()
    in_comment = False
    data_lines: list[str] = []
    for line in lines:
        stripped = line.strip()
        if not in_comment and stripped.startswith("/*"):
            if "*/" not in stripped[2:]:
                in_comment = True
            continue
        if in_comment:
            if "*/" in stripped:
                in_comment = False
            continue
        if not stripped:
            continue
        data_lines.append(line)
    return "\n".join(data_lines)


def pick_column(headers: list[str], preferred: str | None, candidates: list[str]) -> str | None:
    if preferred:
        if preferred in headers:
            return preferred
        low_map = {h.lower(): h for h in headers}
        if preferred.lower() in low_map:
            return low_map[preferred.lower()]
        raise ValueError(f"Column {preferred!r} not found. Available columns: {headers}")

    low_map = {h.lower(): h for h in headers}
    for cand in candidates:
        if cand.lower() in low_map:
            return low_map[cand.lower()]
    for cand in candidates:
        for h in headers:
            if cand.lower() in h.lower():
                return h
    return None


def parse_float(val: str) -> float | None:
    val = val.strip().replace(",", "")
    if not val:
        return None
    try:
        return float(val)
    except ValueError:
        return None


def parse_pangaea_tab(
    text: str,
    base_url: str = "",
    event_col_override: str | None = None,
    url_col_override: str | None = None,
) -> list[DatasetItem]:
    body = strip_pangaea_comment_header(text)
    if not body.strip():
        raise ValueError("Tab file has no data rows after metadata header.")

    reader = csv.DictReader(io.StringIO(body), delimiter="\t")
    if not reader.fieldnames:
        raise ValueError("Could not parse column headers from tab file.")

    headers = [h.strip() for h in reader.fieldnames if h is not None]
    reader.fieldnames = headers

    event_col = pick_column(headers, event_col_override, ["Event", "Event label", "Site", "Station"])
    if not event_col:
        raise ValueError(f"Could not find an Event column. Available: {headers}")

    url_col = pick_column(headers, url_col_override, ["URL image", "URL file", "URL raw", "URL", "Download"])
    date_col = pick_column(headers, None, ["Date/Time", "Date/Time start", "Date"])
    name_col = pick_column(headers, None, ["File name", "Filename", "Name"])
    size_col = pick_column(headers, None, ["File size [kByte]", "File size [kB]", "File size"])

    items: list[DatasetItem] = []
    for idx, row in enumerate(reader, start=1):
        event = (row.get(event_col) or "").strip()
        if not event:
            continue

        raw_url = (row.get(url_col) or "").strip() if url_col else ""
        if not raw_url:
            for val in row.values():
                if val and re.match(r"^https?://", val.strip(), re.IGNORECASE):
                    raw_url = val.strip()
                    break
        if not raw_url:
            continue

        if base_url and not re.match(r"^https?://", raw_url, re.IGNORECASE):
            raw_url = urljoin(base_url, raw_url)

        date_time = (row.get(date_col) or "").strip() if date_col else ""
        file_name = (row.get(name_col) or "").strip() if name_col else ""
        url_basename = Path(urlparse(raw_url).path).name
        if not file_name:
            file_name = url_basename or f"file_{idx}"
        elif "." not in Path(file_name).name and "." in url_basename:
            file_name = f"{file_name}{Path(url_basename).suffix}"

        size_kb = parse_float(row.get(size_col) or "") if size_col else None
        items.append(
            DatasetItem(
                index=idx,
                event=event,
                date_time=date_time,
                file_name=sanitize_name(file_name, f"file_{idx}"),
                size_kb=size_kb,
                url=raw_url,
            )
        )

    if not items:
        raise ValueError(
            "No downloadable URLs found in the tab file. "
            f"Headers were: {headers}. Pass --url-col if the URL column has another name."
        )
    return items


def is_valid_existing_file(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    if path.suffix.lower() == ".zip":
        return zipfile.is_zipfile(path)
    return True


def safe_extract_zip(zip_path: Path, target_dir: Path, strip_single_root: bool = False) -> None:
    tmp_dir = target_dir.parent / f".{target_dir.name}.extracting"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    resolved_root = tmp_dir.resolve()

    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.infolist():
                member_path = (tmp_dir / member.filename).resolve()
                if not member_path.is_relative_to(resolved_root):
                    raise ValueError(f"Unsafe zip member path: {member.filename}")
                if member.is_dir():
                    member_path.mkdir(parents=True, exist_ok=True)
                else:
                    member_path.parent.mkdir(parents=True, exist_ok=True)
                    with zf.open(member, "r") as src, open(member_path, "wb") as dst:
                        shutil.copyfileobj(src, dst, CHUNK_SIZE)

        source_dir = tmp_dir
        if strip_single_root:
            entries = [e for e in tmp_dir.iterdir() if e.name != "__MACOSX"]
            if len(entries) == 1 and entries[0].is_dir():
                source_dir = entries[0]

        if target_dir.exists():
            shutil.rmtree(target_dir)
        target_dir.parent.mkdir(parents=True, exist_ok=True)
        source_dir.rename(target_dir)
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
    except Exception:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
        raise


def download_file(url: str, dest: Path, retries: int = 5, timeout: int = 120) -> int:
    part = dest.with_suffix(dest.suffix + ".part")
    dest.parent.mkdir(parents=True, exist_ok=True)

    for attempt in range(retries):
        existing = part.stat().st_size if part.is_file() else 0
        req_headers = dict(HEADERS)
        if existing > 0:
            req_headers["Range"] = f"bytes={existing}-"

        try:
            with requests.get(url, headers=req_headers, stream=True, timeout=timeout) as resp:
                if resp.status_code == 416:
                    # Range unsatisfiable (possibly already complete or server size changed).
                    part.unlink(missing_ok=True)
                    continue
                if resp.status_code in RETRY_STATUS:
                    raise requests.HTTPError(f"HTTP {resp.status_code}", response=resp)
                resp.raise_for_status()

                if resp.status_code == 206 and existing > 0:
                    mode = "ab"
                    written = existing
                else:
                    mode = "wb"
                    written = 0

                with open(part, mode) as fh:
                    for chunk in resp.iter_content(chunk_size=CHUNK_SIZE):
                        if chunk:
                            fh.write(chunk)
                            written += len(chunk)

                content_len = resp.headers.get("Content-Length")
                if content_len and mode == "wb" and written < int(content_len):
                    raise requests.ConnectionError(
                        f"Incomplete download: got {written} of {content_len} bytes"
                    )

            if dest.suffix.lower() == ".zip" and not zipfile.is_zipfile(part):
                part.unlink(missing_ok=True)
                raise zipfile.BadZipFile(f"Downloaded file is not a valid zip: {dest.name}")

            part.replace(dest)
            return dest.stat().st_size
        except (requests.RequestException, zipfile.BadZipFile, OSError) as exc:
            if attempt == retries - 1:
                raise
            wait = min(60.0, 2.0 * (2**attempt))
            log(f"  [retry {attempt + 1}/{retries - 1}] {dest.name}: {exc} (waiting {wait:.0f}s)")
            time.sleep(wait)
    raise RuntimeError("Unreachable")


def process_item(
    item: DatasetItem,
    out_dir: Path,
    total: int,
    extract: bool,
    remove_zip: bool,
    force: bool,
    retries: int,
) -> dict[str, str]:
    event_dir = out_dir / sanitize_name(item.event)
    dest_file = event_dir / item.file_name

    stem = Path(item.file_name).stem
    extract_name = sanitize_name(f"{item.date_time}_{stem}" if item.date_time else stem)
    extract_dir = event_dir / extract_name if (extract and dest_file.suffix.lower() == ".zip") else None

    result = {
        "event": item.event,
        "date_time": item.date_time,
        "file_name": item.file_name,
        "size_kb": "" if item.size_kb is None else f"{item.size_kb:.0f}",
        "url": item.url,
        "file_path": str(dest_file),
        "extract_dir": str(extract_dir) if extract_dir else "",
        "status": "",
        "error": "",
    }

    try:
        already_extracted = bool(extract_dir and extract_dir.is_dir() and any(extract_dir.iterdir()))
        if not force and already_extracted and remove_zip:
            log(f"[{item.index}/{total}] SKIP (extracted) {item.event}/{extract_dir.name}")
            result["file_path"] = ""
            result["status"] = "skipped_extracted"
            return result

        if not force and is_valid_existing_file(dest_file):
            log(f"[{item.index}/{total}] SKIP (exists)    {item.event}/{item.file_name}")
            status = "skipped"
        else:
            size_hint = f" (~{format_bytes(item.size_kb * 1024)})" if item.size_kb else ""
            log(f"[{item.index}/{total}] GET              {item.event}/{item.file_name}{size_hint}")
            nbytes = download_file(item.url, dest_file, retries=retries)
            log(f"[{item.index}/{total}] OK               {item.event}/{item.file_name} ({format_bytes(nbytes)})")
            status = "downloaded"

        if extract_dir is not None:
            if force or not already_extracted:
                safe_extract_zip(dest_file, extract_dir, strip_single_root=True)
                log(f"[{item.index}/{total}] EXTRACTED        {item.event}/{extract_dir.name}/")
                status = f"{status}+extracted"
            if remove_zip and dest_file.exists():
                dest_file.unlink()
                result["file_path"] = ""

        result["status"] = status
    except Exception as exc:
        log(f"[{item.index}/{total}] FAILED           {item.event}/{item.file_name}: {exc}")
        result["status"] = "failed"
        result["error"] = str(exc)

    return result


def print_summary(items: list[DatasetItem], out_dir: Path) -> None:
    by_event: dict[str, list[DatasetItem]] = defaultdict(list)
    for it in items:
        by_event[it.event].append(it)

    total_kb = sum(it.size_kb or 0.0 for it in items)
    print(f"\nFound {len(items)} files across {len(by_event)} events (reported size: {format_bytes(total_kb * 1024)})")
    print(f"Output directory: {out_dir}\n")
    print(f"{'Event':<20} {'Files':>6} {'Size':>12}")
    print("-" * 40)
    for event in sorted(by_event):
        group = by_event[event]
        ev_kb = sum(it.size_kb or 0.0 for it in group)
        size_str = format_bytes(ev_kb * 1024) if ev_kb > 0 else "unknown"
        print(f"{event:<20} {len(group):>6} {size_str:>12}")
    print()


def write_manifest(rows: list[dict[str, str]], manifest_path: Path) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["event", "date_time", "file_name", "size_kb", "url", "file_path", "extract_dir", "status", "error"]
    merged: dict[tuple[str, str], dict[str, str]] = {}
    if manifest_path.is_file():
        with open(manifest_path, "r", encoding="utf-8-sig", newline="") as fh:
            for existing in csv.DictReader(fh):
                key = (existing.get("event", ""), existing.get("file_name", ""))
                merged[key] = {k: existing.get(k, "") for k in fieldnames}
    for row in rows:
        key = (row.get("event", ""), row.get("file_name", ""))
        merged[key] = {k: row.get(k, "") for k in fieldnames}
    with open(manifest_path, "w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(sorted(merged.values(), key=lambda r: (r["event"], r["date_time"], r["file_name"])))


def parse_local_zip_spec(spec: str) -> tuple[str, Path]:
    if "=" in spec:
        label, path_str = spec.split("=", 1)
        # Guard against Windows drive paths like C:\... having no '=' anyway,
        # but check label is non-empty.
        if label.strip():
            return sanitize_name(label), Path(path_str.strip()).expanduser()
    zip_path = Path(spec.strip()).expanduser()
    return sanitize_name(zip_path.stem), zip_path


def import_local_zips(
    specs: list[str],
    out_dir: Path,
    force: bool,
    dry_run: bool,
) -> list[dict[str, str]]:
    results: list[dict[str, str]] = []
    for spec in specs:
        folder_name, zip_path = parse_local_zip_spec(spec)
        if not zip_path.is_file():
            log(f"[local-zip] FAILED: file not found: {zip_path}")
            results.append(
                {
                    "event": folder_name,
                    "date_time": "",
                    "file_name": zip_path.name,
                    "size_kb": "",
                    "url": str(zip_path),
                    "file_path": str(zip_path),
                    "extract_dir": "",
                    "status": "failed",
                    "error": f"File not found: {zip_path}",
                }
            )
            continue

        size_bytes = zip_path.stat().st_size
        target_dir = out_dir / folder_name
        row = {
            "event": folder_name,
            "date_time": "",
            "file_name": zip_path.name,
            "size_kb": f"{size_bytes / 1024:.0f}",
            "url": str(zip_path.resolve()),
            "file_path": str(zip_path.resolve()),
            "extract_dir": str(target_dir),
            "status": "",
            "error": "",
        }

        if dry_run:
            with zipfile.ZipFile(zip_path, "r") as zf:
                nfiles = sum(1 for i in zf.infolist() if not i.is_dir())
            log(f"[local-zip] DRY-RUN {zip_path.name} ({format_bytes(size_bytes)}, {nfiles} files) -> {target_dir}")
            row["status"] = "dry_run"
            results.append(row)
            continue

        already = target_dir.is_dir() and any(target_dir.iterdir())
        if already and not force:
            log(f"[local-zip] SKIP (exists) {folder_name}/")
            row["status"] = "skipped_extracted"
            results.append(row)
            continue

        try:
            log(f"[local-zip] EXTRACTING {zip_path.name} ({format_bytes(size_bytes)}) -> {target_dir}")
            safe_extract_zip(zip_path, target_dir, strip_single_root=True)
            nfiles = sum(1 for p in target_dir.rglob("*") if p.is_file())
            log(f"[local-zip] OK         {folder_name}/ ({nfiles} files)")
            row["status"] = "extracted_local"
        except Exception as exc:
            log(f"[local-zip] FAILED     {zip_path.name}: {exc}")
            row["status"] = "failed"
            row["error"] = str(exc)
        results.append(row)
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Download a PANGAEA dataset and organize files into folders by Event."
    )
    src = parser.add_mutually_exclusive_group(required=False)
    src.add_argument(
        "--url",
        help="PANGAEA dataset URL or DOI (e.g. https://doi.pangaea.de/10.1594/PANGAEA.XXXXXX)",
    )
    src.add_argument(
        "--tab",
        type=Path,
        help="Local tab-delimited text file downloaded from PANGAEA.",
    )
    parser.add_argument(
        "--local-zip",
        action="append",
        default=[],
        help="Include a local .zip file extracted into its own folder under --out. "
        "Format: PATH or FOLDER_NAME=PATH (repeatable; original zip is kept).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        help=f"Destination folder (default: {DEFAULT_OUT})",
    )
    parser.add_argument(
        "--events",
        nargs="+",
        help="Optional list of Event names to download (case-insensitive).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=3,
        help="Concurrent downloads (default: 3; keep low to be polite to PANGAEA).",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=5,
        help="Retries per file on network/server errors (default: 5).",
    )
    parser.add_argument(
        "--extract",
        action="store_true",
        help="Extract downloaded .zip files into <Event>/<Date>_<FileName>/.",
    )
    parser.add_argument(
        "--remove-zip",
        action="store_true",
        help="Delete .zip after successful extraction (only used with --extract).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download (and re-extract) files even if they already exist.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Parse metadata and show summary by Event without downloading.",
    )
    parser.add_argument("--event-col", help="Override Event column name.")
    parser.add_argument("--url-col", help="Override URL column name (e.g. 'URL image').")

    args = parser.parse_args(argv)
    if not args.url and not args.tab and not args.local_zip:
        parser.error("Provide at least one of --url, --tab, or --local-zip.")

    out_dir: Path = args.out.resolve()
    items: list[DatasetItem] = []

    if args.url or args.tab:
        if args.url:
            tab_url = normalize_pangaea_tab_url(args.url)
            log(f"Fetching PANGAEA metadata: {tab_url}")
            tab_text = fetch_text(tab_url, retries=args.retries)
            if not args.dry_run:
                out_dir.mkdir(parents=True, exist_ok=True)
                (out_dir / "metadata.tab").write_text(tab_text, encoding="utf-8")
            base_url = tab_url
        else:
            tab_path: Path = args.tab
            if not tab_path.is_file():
                log(f"ERROR: tab file not found: {tab_path}")
                return 2
            tab_text = tab_path.read_text(encoding="utf-8-sig")
            base_url = ""

        items = parse_pangaea_tab(
            tab_text,
            base_url=base_url,
            event_col_override=args.event_col,
            url_col_override=args.url_col,
        )

        if args.events:
            wanted = {e.strip().lower() for e in args.events}
            items = [it for it in items if it.event.lower() in wanted]
            if not items:
                log(f"ERROR: no rows matched --events {args.events}")
                return 2
            for i, it in enumerate(items, start=1):
                it.index = i

        print_summary(items, out_dir)

    if args.dry_run:
        if args.local_zip:
            import_local_zips(args.local_zip, out_dir, force=args.force, dry_run=True)
        return 0

    out_dir.mkdir(parents=True, exist_ok=True)
    workers = max(1, args.workers)
    results: list[dict[str, str]] = []
    started = time.time()

    if items:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [
                pool.submit(
                    process_item,
                    item,
                    out_dir,
                    len(items),
                    args.extract,
                    args.remove_zip,
                    args.force,
                    args.retries,
                )
                for item in items
            ]
            for fut in as_completed(futures):
                results.append(fut.result())

    if args.local_zip:
        results.extend(import_local_zips(args.local_zip, out_dir, force=args.force, dry_run=False))

    manifest_path = out_dir / "manifest.csv"
    write_manifest(results, manifest_path)

    failed = [r for r in results if r["status"] == "failed"]
    elapsed = time.time() - started
    print(f"\nDone in {elapsed:.1f}s. Total: {len(results)}, Failed: {len(failed)}")
    print(f"Manifest saved to: {manifest_path}")
    if failed:
        print("Failed files (re-run the same command to retry only failed/missing files):")
        for r in failed:
            print(f"  - {r['event']}/{r['file_name']}: {r['error']}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
