"""
common/runner.py - Run one step the same way every time (ตัวรันขั้นตอนมาตรฐาน)
==========================================================================

Every step module only has to define::

    STEP_ID = "00"
    def run(params, report, log) -> str | None:   # returns "ok"/"warning"/"failed" or None (= auto)

``execute_step`` does the rest:
  1. load the step's parameter block and create a StepReport
  2. open a log file  pipeline/outputs/logs/stepXX.log
  3. call ``run()``  (exceptions are caught and recorded as "failed")
  4. save the report and rebuild the progress page

``step_main`` lets a step file be run directly:
    python pipeline/steps/step00_setup.py --set step00.min_free_disk_gb=5
"""
from __future__ import annotations

import argparse
import importlib
import traceback

from .config import Params, load_params
from .registry import get_step
from .report import StepReport
from .utils import get_logger


def execute_step(step_id: str, params: Params) -> dict:
    """Run a step by id and return its finished report (dict)."""
    step = get_step(step_id)
    module = importlib.import_module(step["module"])

    # Snapshot = this step's own block + global values it may rely on.
    snapshot = {
        "step": params.section(f"step{step_id}"),
        "paths": params.get("paths"),
        "seed": params.get("project", {}).get("seed"),
    }
    report = StepReport(step_id, step["title"], snapshot, params.get("_meta"))
    log = get_logger(f"step{step_id}", params.path("logs") / f"step{step_id}.log")
    log.info("=" * 70)
    log.info("STEP %s - %s", step_id, step["title"])
    log.info("=" * 70)

    try:
        status = module.run(params, report, log)
        report.finish(status)
    except Exception as exc:  # record the failure instead of crashing the pipeline
        log.error("step crashed: %s", exc)
        report.note("Exception: " + "".join(traceback.format_exception_only(type(exc), exc)).strip())
        report.note(traceback.format_exc())
        report.finish("failed")

    out = report.save(params.path("reports"))
    log.info("status=%s  duration=%ss  report=%s", report.data["status"], report.data["duration_s"], out)

    # Keep the dashboard in sync after every run.
    from progress.build_progress_page import build_page
    html = build_page(params)
    log.info("progress page updated: %s", html)
    return report.data


def step_main(step_id: str) -> None:
    """Command-line entry point used at the bottom of every step file."""
    ap = argparse.ArgumentParser(description=f"Run A2-CBS pipeline step {step_id}")
    ap.add_argument("--params", default=None, help="alternative params.yaml")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override a parameter, e.g. --set step00.min_free_disk_gb=5")
    args = ap.parse_args()
    result = execute_step(step_id, load_params(args.params, args.set))
    raise SystemExit(0 if result["status"] != "failed" else 1)
