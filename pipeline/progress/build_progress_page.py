"""
progress/build_progress_page.py - Generate the project progress dashboard
สร้างหน้า HTML แสดงความคืบหน้าของโครงการ (สำหรับนำเสนอ)
=====================================================================

How it works (หลักการ)
---------------------
1. ``compute_state()`` inspects the REAL project: which step scripts exist,
   which reports were produced, and which data folders are still empty.
2. The state (plus project info and the document's known limitations) is
   serialised to JSON and injected into ``template.html``.
3. JavaScript inside the template renders the page. The result is ONE
   self-contained HTML file - no server, no internet needed; it can be opened
   offline, projected, or printed to PDF for a presentation.

Run:   python pipeline/progress/build_progress_page.py
       (also called automatically after every step)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.config import Params, load_params
from common.registry import LIMITATIONS
from common.status import compute_state
from common.utils import now_iso

TEMPLATE = Path(__file__).with_name("template.html")
PLACEHOLDER = "/*__STATE_JSON__*/null"


def build_page(params: Params) -> Path:
    """Write pipeline/progress.html and return its path."""
    state = compute_state(params)
    payload = {
        "generated_at": now_iso(),
        "project": params.get("project", {}),
        "targets": params.get("targets", {}),
        "limitations": LIMITATIONS,
        **state,
    }
    # Make the JSON safe to embed inside <script>: "</" would close the tag.
    blob = json.dumps(payload, ensure_ascii=False, default=str).replace("</", "<\\/")
    html = TEMPLATE.read_text(encoding="utf-8").replace(PLACEHOLDER, blob)
    out = params.path("progress_html")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out


if __name__ == "__main__":
    print("written:", build_page(load_params()))
