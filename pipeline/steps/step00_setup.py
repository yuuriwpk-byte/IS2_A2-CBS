"""
STEP 00 - Project setup & environment check
ขั้นตอนที่ 00 - เตรียมโครงสร้างโปรเจกต์และตรวจสภาพแวดล้อม
===========================================================

Purpose (วัตถุประสงค์)
----------------------
Before touching any data we make sure the machine can run the whole project:

  00.1  Python version          >= step00.min_python
  00.2  Python packages         each one >= its minimum version
  00.3  GPU                     optional, but training (Step 04) is much faster
  00.4  Free disk space         >= step00.min_free_disk_gb
  00.5  Folder tree             data/ and models/ folders the next steps expect
  00.6  Folder notes            _README_DATA.txt explaining what goes in each folder

Tunable parameters (params.yaml -> step00)
------------------------------------------
  min_python, min_free_disk_gb, check_gpu, create_folders, write_folder_notes,
  packages[], folders[]

Run it
------
  python pipeline/run_pipeline.py --step 00
  python pipeline/steps/step00_setup.py --set step00.min_free_disk_gb=5

Output
------
  pipeline/outputs/reports/step00.json   (environment facts + anything missing)
  pipeline/outputs/logs/step00.log
"""
from __future__ import annotations

import importlib
import platform
import shutil
import sys
from importlib import metadata
from pathlib import Path

# --- allow "python pipeline/steps/step00_setup.py" (adds pipeline/ to sys.path)
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.config import PROJECT_ROOT, Params
from common.report import StepReport
from common.utils import version_tuple

STEP_ID = "00"

# Steps whose packages must be present NOW (missing -> step fails).
# Packages for later steps only produce a warning.
_IMMEDIATE_STEPS = {"00", "01"}


# =============================================================================
# 00.1  Python version
# =============================================================================
def check_python(cfg: dict, report: StepReport, log) -> None:
    current = platform.python_version()
    ok = version_tuple(current) >= version_tuple(cfg["min_python"])
    report.metric("python_version", current)
    report.metric("platform", f"{platform.system()} {platform.release()} ({platform.machine()})")
    report.check("Python version", ok, f"{current} (need >= {cfg['min_python']})")
    log.info("00.1 Python %s -> %s", current, "OK" if ok else "TOO OLD")
    if not ok:
        report.need(f"Python >= {cfg['min_python']}", "interpreter", "language features used by the pipeline",
                    "Install a newer Python from python.org", "blocker")


# =============================================================================
# 00.2  Packages
# =============================================================================
def _installed_version(import_name: str, pip_name: str) -> str | None:
    """Return the installed version string, or None if the package is missing.

    1) Ask pip's metadata first: it does not execute the package, so it works
       even when importing has side effects (e.g. ultralytics writes settings
       to AppData on import, which can fail on locked-down machines).
    2) Fall back to importing the module and reading ``__version__``.
    """
    try:
        return metadata.version(pip_name.split("[")[0])   # "uvicorn[standard]" -> "uvicorn"
    except metadata.PackageNotFoundError:
        pass
    try:
        module = importlib.import_module(import_name)
    except Exception:
        return None
    return str(getattr(module, "__version__", "unknown"))


def check_packages(cfg: dict, report: StepReport, log) -> None:
    table = []
    for pkg in cfg["packages"]:
        ver = _installed_version(pkg["import"], pkg["pip"])
        ok = ver is not None and (ver == "unknown" or version_tuple(ver) >= version_tuple(pkg["min"]))
        immediate = pkg["needed_from"] in _IMMEDIATE_STEPS
        severity = "blocker" if immediate else "warning"
        table.append({"package": pkg["pip"], "installed": ver or "-", "min": pkg["min"],
                      "needed_from": pkg["needed_from"], "ok": ok})
        report.check(f"package {pkg['pip']}", ok,
                     f"installed {ver or 'none'} (need >= {pkg['min']}, from step {pkg['needed_from']})", severity)
        log.info("00.2 %-20s %-12s need>=%-6s step %-4s %s", pkg["pip"], ver or "MISSING",
                 pkg["min"], pkg["needed_from"], "OK" if ok else "!!")
        if not ok:
            report.need(f"Python package {pkg['pip']} >= {pkg['min']}", "pip",
                        f"required from step {pkg['needed_from']}",
                        f"pip install \"{pkg['pip']}>={pkg['min']}\"", severity)
    report.metric("packages", table)


# =============================================================================
# 00.3  GPU (optional)
# =============================================================================
def check_gpu(cfg: dict, report: StepReport, log) -> None:
    if not cfg.get("check_gpu", True):
        report.metric("gpu", "not checked")
        return
    try:
        import torch
        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            mem = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
            info = f"{name} ({mem:.1f} GB), CUDA {torch.version.cuda}"
            report.check("GPU available", True, info)
        else:
            info = "none (CPU only)"
            report.check("GPU available", False, "CPU only - Step 04 training will be slow", "info")
            report.need("CUDA GPU (recommended)", "hardware", "Training YOLO26s and EfficientNet-B3 on CPU "
                        "takes many hours", "Use a CUDA GPU machine or Google Colab for Step 04", "info")
        report.metric("torch_version", torch.__version__)
    except Exception as exc:  # torch missing or broken
        info = f"unknown (torch not importable: {exc.__class__.__name__})"
    report.metric("gpu", info)
    log.info("00.3 GPU: %s", info)


# =============================================================================
# 00.4  Disk space
# =============================================================================
def check_disk(cfg: dict, report: StepReport, log) -> None:
    usage = shutil.disk_usage(PROJECT_ROOT)
    free_gb = usage.free / 1024 ** 3
    ok = free_gb >= cfg["min_free_disk_gb"]
    report.metric("disk_free_gb", round(free_gb, 1))
    report.check("Free disk space", ok, f"{free_gb:.1f} GB free (want >= {cfg['min_free_disk_gb']} GB)", "warning")
    log.info("00.4 Disk: %.1f GB free -> %s", free_gb, "OK" if ok else "LOW")
    if not ok:
        report.need(f">= {cfg['min_free_disk_gb']} GB free disk", str(PROJECT_ROOT.anchor),
                    "images, enhanced copies, crops and checkpoints", "Free space or move data/ to a bigger drive",
                    "warning")


# =============================================================================
# 00.5 / 00.6  Folder tree + notes
# =============================================================================
def create_folders(params: Params, cfg: dict, report: StepReport, log) -> None:
    if not cfg.get("create_folders", True):
        log.info("00.5 folder creation disabled (step00.create_folders=false)")
        return
    created = 0
    for item in cfg["folders"]:
        folder = params.abspath(item["path"])
        if not folder.exists():
            folder.mkdir(parents=True, exist_ok=True)
            created += 1
        if cfg.get("write_folder_notes", True):
            note = folder / "_README_DATA.txt"
            note.write_text(
                f"A2-CBS pipeline - folder: {item['path']}\n"
                f"{'-' * 60}\n{item['note']}\n\n"
                "This note was written by pipeline/steps/step00_setup.py.\n"
                "Edit the text in pipeline/params.yaml (step00.folders).\n",
                encoding="utf-8")
    for key in ("outputs", "reports", "logs"):
        params.path(key).mkdir(parents=True, exist_ok=True)
    report.metric("folders_total", len(cfg["folders"]))
    report.metric("folders_created_now", created)
    report.artifact("data/", "dataset folder tree with _README_DATA.txt notes")
    report.artifact("models/", "model weights folder tree")
    report.check("Folder tree", True, f"{len(cfg['folders'])} folders present ({created} created now)")
    log.info("00.5 Folders: %d defined, %d created now", len(cfg["folders"]), created)


# =============================================================================
# Entry point used by the runner
# =============================================================================
def run(params: Params, report: StepReport, log) -> str | None:
    cfg = params.section("step00")
    check_python(cfg, report, log)
    check_packages(cfg, report, log)
    check_gpu(cfg, report, log)
    check_disk(cfg, report, log)
    create_folders(params, cfg, report, log)
    report.note("Environment verified. Next: put images into data/raw/* and run Step 01.")
    return None          # None -> status decided automatically from the checks


if __name__ == "__main__":
    from common.runner import step_main
    step_main(STEP_ID)
