"""
common/config.py - Load parameters (โหลดพารามิเตอร์)
====================================================

What this file does
-------------------
1. Reads ``pipeline/params.yaml`` (the single source of all tunable values).
2. Applies command-line overrides such as ``--set step00.min_free_disk_gb=5``
   so you can experiment without editing the YAML.
3. Converts relative paths into absolute paths under the project root.

Why it exists
-------------
Keeping parameters out of the code makes every experiment reproducible: the
exact values used are copied into each step's JSON report (see report.py).
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Iterable

import yaml

# ---------------------------------------------------------------------------
# Fixed anchor folders. Everything else is resolved relative to these.
#   PIPELINE_DIR  = .../IS2_A2-CBS/pipeline
#   PROJECT_ROOT  = .../IS2_A2-CBS
# ---------------------------------------------------------------------------
PIPELINE_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = PIPELINE_DIR.parent
DEFAULT_PARAMS_FILE = PIPELINE_DIR / "params.yaml"


class Params(dict):
    """A normal ``dict`` with a few helpers for paths and sections.

    Example
    -------
    >>> p = load_params()
    >>> p.path("reports")          # absolute Path of paths.reports
    >>> p.section("step00")        # dict of the step00 block (empty if absent)
    >>> p.abspath("data/labels")   # any project-relative path -> absolute
    """

    def section(self, name: str) -> dict:
        """Return a parameter block (e.g. ``"step00"``); empty dict if missing."""
        return dict(self.get(name) or {})

    def abspath(self, rel: str | Path) -> Path:
        """Turn a project-relative path into an absolute one."""
        p = Path(rel)
        return p if p.is_absolute() else PROJECT_ROOT / p

    def path(self, key: str) -> Path:
        """Absolute path of an entry in the ``paths:`` block."""
        return self.abspath(self["paths"][key])


# ---------------------------------------------------------------------------
# Command-line override helpers
# ---------------------------------------------------------------------------
def _deep_set(tree: dict, dotted_key: str, value: Any) -> None:
    """Set ``tree["a"]["b"]["c"] = value`` from the key ``"a.b.c"``.

    Intermediate dictionaries are created if they do not exist yet.
    """
    node = tree
    parts = dotted_key.split(".")
    for part in parts[:-1]:
        node = node.setdefault(part, {})
    node[parts[-1]] = value


def parse_overrides(items: Iterable[str] | None) -> dict[str, Any]:
    """Parse ``["step00.min_free_disk_gb=5", "project.seed=7"]``.

    The right-hand side is parsed as YAML, so numbers, booleans and lists
    keep their type: ``x=5`` -> int, ``x=true`` -> bool, ``x=[1,2]`` -> list.
    """
    result: dict[str, Any] = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"override must look like key=value, got: {item!r}")
        key, raw = item.split("=", 1)
        result[key.strip()] = yaml.safe_load(raw)
    return result


def load_params(path: str | Path | None = None, overrides: Iterable[str] | None = None) -> Params:
    """Load params.yaml and apply overrides.

    Parameters
    ----------
    path : optional path to an alternative YAML file (e.g. for a sweep).
    overrides : list of ``"dotted.key=value"`` strings from ``--set``.
    """
    file = Path(path) if path else DEFAULT_PARAMS_FILE
    with open(file, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    data = copy.deepcopy(data)
    applied = parse_overrides(overrides)
    for key, value in applied.items():
        _deep_set(data, key, value)
    params = Params(data)
    # Remember where values came from -> written into every report.
    params["_meta"] = {"params_file": str(file), "overrides": applied}
    return params
