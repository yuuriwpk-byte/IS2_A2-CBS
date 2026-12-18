"""
run_pipeline.py - Main entry point of the A2-CBS pipeline (ตัวควบคุม Pipeline หลัก)
===============================================================================

Examples (run from the project root)
------------------------------------
  python pipeline/run_pipeline.py --list                 # show every step + status
  python pipeline/run_pipeline.py --step 00              # run one step
  python pipeline/run_pipeline.py --step 00 --step 01    # run several, in that order
  python pipeline/run_pipeline.py --all                  # run every READY step in order,
                                                         #   stop at the first failure
  python pipeline/run_pipeline.py --progress             # only rebuild progress.html
  python pipeline/run_pipeline.py --step 00 --set step00.min_free_disk_gb=5

Design (หลักการออกแบบ)
---------------------
* The ORDER of steps comes from common/registry.py (follows the workflow doc).
* The VALUES come from params.yaml (+ --set overrides).
* The CODE of each step lives in steps/stepXX_*.py and can also be run alone.
* After every step the progress page is regenerated automatically.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))   # make common/, steps/ importable

from common.config import load_params
from common.registry import STEPS
from common.runner import execute_step
from common.status import compute_state
from progress.build_progress_page import build_page

# Short symbols for the terminal table
ICON = {"done": "[DONE]", "ready": "[READY]", "failed": "[FAIL]", "blocked": "[BLOCKED]",
        "waiting": "[WAIT]", "planned": "[PLANNED]"}


def print_status(params) -> dict:
    """Print the roadmap with each step's live status."""
    state = compute_state(params)
    print(f"\nA2-CBS pipeline  -  {state['done']}/{state['total']} steps done ({state['percent']}%)\n")
    for s in state["steps"]:
        extra = ""
        if s["status"] == "blocked":
            extra = "  missing: " + ", ".join(i["label"] for i in s["inputs_checked"] if i["required"] and not i["ok"])
        elif s["status"] == "waiting":
            extra = "  waits for: " + ", ".join(s["deps_pending"])
        print(f"  {s['id']:>4}  {ICON[s['status']]:<10} {s['title']}{extra}")
    blockers = [m for m in state["missing"] if m["severity"] == "blocker"]
    print(f"\n  Missing items: {len(state['missing'])} ({len(blockers)} blockers) - see progress.html\n")
    return state


def main() -> None:
    ap = argparse.ArgumentParser(description="A2-CBS step-by-step pipeline")
    ap.add_argument("--step", action="append", default=[], help="step id to run (repeatable)")
    ap.add_argument("--all", action="store_true", help="run every ready step in order")
    ap.add_argument("--list", action="store_true", help="show steps and status")
    ap.add_argument("--progress", action="store_true", help="only rebuild progress.html")
    ap.add_argument("--params", default=None, help="alternative params.yaml")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a parameter")
    args = ap.parse_args()

    params = load_params(args.params, args.set)

    if args.progress:
        print("progress page:", build_page(params))
        return
    if args.list or not (args.step or args.all):
        print_status(params)
        if not (args.step or args.all):
            return

    to_run: list[str] = list(args.step)
    if args.all:
        # Re-evaluate after each run, because finishing one step can unlock the next.
        while True:
            state = compute_state(params)
            nxt = next((s["id"] for s in state["steps"] if s["status"] == "ready"), None)
            if nxt is None:
                break
            if execute_step(nxt, params)["status"] == "failed":
                print(f"step {nxt} failed - stopping.")
                break
        print_status(params)
        return

    known = {s["id"] for s in STEPS}
    for sid in to_run:
        if sid not in known:
            raise SystemExit(f"unknown step {sid!r}. Use --list to see step ids.")
        if execute_step(sid, params)["status"] == "failed":
            print(f"step {sid} failed - stopping.")
            break
    print_status(params)


if __name__ == "__main__":
    main()
