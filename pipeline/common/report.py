"""
common/report.py - Step report (บันทึกผลการรันแต่ละขั้นตอน)
=========================================================

Every step fills a ``StepReport`` while it runs. When the step finishes the
report is saved as ``pipeline/outputs/reports/stepXX.json`` and one summary
line is appended to ``history.jsonl``.

The progress page (progress/build_progress_page.py) reads these files, so the
dashboard always shows real results - not hand-typed claims.

What is recorded (สิ่งที่ถูกบันทึก)
----------------------------------
* status      : ok | warning | failed       (overall result)
* params      : exact parameter values used (traceability)
* checks      : list of pass/fail checks with details
* metrics     : numbers produced by the step (counts, accuracy, Delta-E ...)
* missing     : data / files / packages still needed  -> "Missing data" panel
* artifacts   : files the step created
* notes       : free-text remarks
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from .utils import now_iso, write_json

# Allowed severities for missing items, most serious first.
SEVERITIES = ("blocker", "warning", "info")


class StepReport:
    def __init__(self, step_id: str, title: str, params_used: dict, meta: dict | None = None):
        self._t0 = time.perf_counter()
        self.data: dict[str, Any] = {
            "step_id": step_id,
            "title": title,
            "status": "running",
            "started_at": now_iso(),
            "finished_at": None,
            "duration_s": None,
            "params": params_used,          # snapshot of the step's parameter block
            "params_meta": meta or {},      # which YAML file + CLI overrides
            "checks": [],
            "metrics": {},
            "missing": [],
            "artifacts": [],
            "notes": [],
        }

    # ------------------------------------------------------------------ fill
    def check(self, name: str, ok: bool, detail: str = "", severity: str = "blocker") -> bool:
        """Record one pass/fail test. ``severity`` only matters when ok=False."""
        self.data["checks"].append({"name": name, "ok": bool(ok), "detail": detail,
                                    "severity": None if ok else severity})
        return ok

    def metric(self, key: str, value: Any) -> None:
        """Store a number / small value produced by the step."""
        self.data["metrics"][key] = value

    def need(self, what: str, where: str = "", why: str = "", fix: str = "",
             severity: str = "blocker") -> None:
        """Declare something that is still missing (data, file, package...)."""
        assert severity in SEVERITIES, severity
        self.data["missing"].append({"what": what, "where": where, "why": why,
                                     "fix": fix, "severity": severity})

    def artifact(self, path: Path | str, description: str = "") -> None:
        """Remember a file/folder created by the step."""
        self.data["artifacts"].append({"path": str(path), "description": description})

    def note(self, text: str) -> None:
        self.data["notes"].append(text)

    # ---------------------------------------------------------------- finish
    def auto_status(self) -> str:
        """failed if any blocker check failed, warning if any other check failed."""
        failed = [c for c in self.data["checks"] if not c["ok"]]
        if any(c["severity"] == "blocker" for c in failed):
            return "failed"
        if failed or any(m["severity"] == "warning" for m in self.data["missing"]):
            return "warning"
        return "ok"

    def finish(self, status: str | None = None) -> dict:
        self.data["status"] = status or self.auto_status()
        self.data["finished_at"] = now_iso()
        self.data["duration_s"] = round(time.perf_counter() - self._t0, 2)
        return self.data

    def save(self, reports_dir: Path) -> Path:
        """Write stepXX.json and append a line to history.jsonl."""
        out = reports_dir / f"step{self.data['step_id']}.json"
        write_json(out, self.data)
        hist = reports_dir / "history.jsonl"
        line = {k: self.data[k] for k in ("step_id", "title", "status", "started_at", "duration_s")}
        line["n_missing"] = len(self.data["missing"])
        line["overrides"] = self.data["params_meta"].get("overrides", {})
        import json
        with open(hist, "a", encoding="utf-8") as f:
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
        return out
