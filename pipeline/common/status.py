"""
common/status.py - Work out the state of every step (คำนวณสถานะของทุกขั้นตอน)
==========================================================================

Status rules, checked in this order (กฎการกำหนดสถานะ):

  planned  - the step's .py file has not been written yet
  done     - last report says ok / warning
  failed   - last report says failed
  blocked  - script exists, but REQUIRED input data is missing
  waiting  - script exists and data is present, but a prerequisite step is not done
  ready    - everything is in place; the step can be run now

The same function is used by ``run_pipeline.py --list`` and the HTML page,
so the terminal and the dashboard always agree.
"""
from __future__ import annotations

from pathlib import Path

from .config import PIPELINE_DIR, Params
from .registry import PHASES, STEPS
from .utils import count_images, read_json


def module_file(step: dict) -> Path:
    """``steps.step00_setup`` -> ``pipeline/steps/step00_setup.py``"""
    return PIPELINE_DIR / (step["module"].replace(".", "/") + ".py")


def check_input(params: Params, spec: dict) -> dict:
    """Check one input requirement and return a result dict with ``ok`` and ``found``."""
    path = params.abspath(spec["path"])
    kind = spec["type"]
    if kind == "file":
        found = int(path.is_file())
        need = 1
    elif kind == "glob":
        found = sum(1 for p in path.glob(spec.get("pattern", "*")) if p.is_file()) if path.exists() else 0
        need = spec.get("min", 1)
    else:  # "images"
        found = count_images(path, params["image_extensions"], spec.get("pattern", "**/*"))
        need = spec.get("min", 1)
    return {**spec, "found": found, "need": need, "ok": found >= need}


def compute_state(params: Params) -> dict:
    """Return the full project state used by the dashboard."""
    reports_dir = params.path("reports")
    steps_out: list[dict] = []
    status_by_id: dict[str, str] = {}

    for step in STEPS:                              # STEPS is already in dependency order
        report = read_json(reports_dir / f"step{step['id']}.json")
        inputs = [check_input(params, spec) for spec in step["inputs"]]
        script_ok = module_file(step).exists()
        missing_required = [i for i in inputs if i["required"] and not i["ok"]]
        deps_pending = [d for d in step["depends_on"] if status_by_id.get(d) != "done"]

        if not script_ok:
            status = "planned"
        elif report and report.get("status") in ("ok", "warning"):
            status = "done"
        elif report and report.get("status") == "failed":
            status = "failed"
        elif missing_required:
            status = "blocked"
        elif deps_pending:
            status = "waiting"
        else:
            status = "ready"
        status_by_id[step["id"]] = status

        steps_out.append({
            **step,
            "status": status,
            "script": str(module_file(step).relative_to(PIPELINE_DIR.parent)).replace("\\", "/"),
            "script_exists": script_ok,
            "inputs_checked": inputs,
            "deps_pending": deps_pending,
            "report": report,
        })

    # ------------------------------------------------------------- missing data
    # 1) required/optional inputs declared in the registry
    # 2) "missing" items written by steps that already ran (e.g. packages)
    missing: list[dict] = []
    for s in steps_out:
        for i in s["inputs_checked"]:
            if not i["ok"]:
                missing.append({
                    "step": s["id"], "what": i["label"], "where": i["path"], "why": i.get("why", ""),
                    "found": i["found"], "need": i["need"],
                    "severity": "blocker" if i["required"] else "warning",
                    "fix": f"Put at least {i['need']} item(s) in {i['path']}",
                })
        for m in (s["report"] or {}).get("missing", []):
            missing.append({"step": s["id"], **m})
    order = {"blocker": 0, "warning": 1, "info": 2}
    missing.sort(key=lambda m: (order.get(m["severity"], 3), m["step"]))

    # ---------------------------------------------------------------- summary
    counts: dict[str, int] = {}
    for s in steps_out:
        counts[s["status"]] = counts.get(s["status"], 0) + 1
    total = len(steps_out)
    done = counts.get("done", 0)
    current = next((s for s in steps_out if s["status"] != "done"), None)

    # Data sources (document step 1)
    sources = []
    for key, src in (params.get("data_sources") or {}).items():
        n = count_images(params.abspath(src["path"]), params["image_extensions"])
        sources.append({"key": key, **src, "count": n})

    history = []
    hist_file = reports_dir / "history.jsonl"
    if hist_file.exists():
        import json
        for line in hist_file.read_text(encoding="utf-8").splitlines()[-30:]:
            try:
                history.append(json.loads(line))
            except json.JSONDecodeError:
                pass

    return {
        "phases": PHASES,
        "steps": steps_out,
        "missing": missing,
        "counts": counts,
        "total": total,
        "done": done,
        "percent": round(100.0 * done / total, 1) if total else 0.0,
        "current_step": current["id"] if current else None,
        "sources": sources,
        "history": list(reversed(history)),
    }
