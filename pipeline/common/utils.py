"""
common/utils.py - Small shared helpers (ฟังก์ชันช่วยที่ใช้ร่วมกัน)
==============================================================

* ``get_logger``   - log to console AND to a file in pipeline/outputs/logs
* ``count_images`` - count image files in a folder (used for "missing data")
* ``read_json`` / ``write_json`` - UTF-8 JSON I/O
* ``now_iso``      - timestamp string used in reports
"""
from __future__ import annotations

import json
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

# Windows consoles may not use UTF-8; never crash on Thai text in logs.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(errors="replace")
    except (AttributeError, ValueError):
        pass


def now_iso() -> str:
    """Current local time, e.g. ``2026-12-06T14:30:00``."""
    return datetime.now().isoformat(timespec="seconds")


def get_logger(name: str, log_file: Path | None = None) -> logging.Logger:
    """Create a logger that prints to the console and (optionally) a file.

    Each step gets its own log file so a run can be traced afterwards.
    """
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()          # avoid duplicate lines when re-run
    logger.propagate = False
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%H:%M:%S")

    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(fmt)
    logger.addHandler(console)

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, mode="w", encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    return logger


def count_images(folder: Path, extensions: Iterable[str], pattern: str = "**/*") -> int:
    """Count image files under ``folder`` (recursive by default).

    ``pattern`` lets a caller restrict the search, e.g. ``"*/images/*"``.
    Returns 0 if the folder does not exist.
    """
    if not folder.exists():
        return 0
    exts = {e.lower() for e in extensions}
    return sum(1 for p in folder.glob(pattern) if p.is_file() and p.suffix.lower() in exts)


def read_json(path: Path, default: Any = None) -> Any:
    """Read a JSON file; return ``default`` if it does not exist or is broken."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def write_json(path: Path, data: Any) -> None:
    """Write pretty, UTF-8 JSON (Thai text stays readable)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def version_tuple(text: str) -> tuple[int, ...]:
    """``"2.3.5+cu121"`` -> ``(2, 3, 5)``; used to compare package versions."""
    out = []
    for part in str(text).replace("-", ".").replace("+", ".").split("."):
        digits = "".join(ch for ch in part if ch.isdigit())
        if digits == "":
            break
        out.append(int(digits))
    return tuple(out)
