"""
common/registry.py - The project roadmap (แผนที่ขั้นตอนทั้งหมดของโครงการ)
=====================================================================

This is the ONE place that lists every step of the A2-CBS process, derived
from ``A2-CBS_System_Workflow.md``. Both ``run_pipeline.py`` and the progress
page read it, so they can never disagree.

Each step is a dict with:
  id          : "00", "01", "02a" ...  (also the report file name stepXX.json)
  phase       : which phase of the workflow document it belongs to
  title/_th   : English / Thai name
  module      : python module that implements it (steps/xxx.py)
  objective   : what the step achieves
  methods     : techniques used (shown on the dashboard)
  inputs      : data the step needs  -> used to detect MISSING DATA
                 type "images": folder with >= min image files
                 type "file"  : one file must exist
                 type "glob"  : >= min files matching a glob pattern
  depends_on  : steps that must be finished first
  outputs     : what it produces
  baseline    : results REPORTED in the workflow document (to reproduce)

A step whose module file does not exist yet is shown as "Planned".
"""
from __future__ import annotations

# ---------------------------------------------------------------------------
# Phases follow the document's structure (Training steps 1-6, then inference)
# ---------------------------------------------------------------------------
PHASES = [
    {"id": "P0", "name": "Setup", "name_th": "เตรียมระบบ"},
    {"id": "P1", "name": "1 · Data Collection", "name_th": "เก็บข้อมูลภาพ"},
    {"id": "P2", "name": "2 · Image Enhancement", "name_th": "ปรับปรุงคุณภาพภาพ"},
    {"id": "P3", "name": "3 · Labelling & Split", "name_th": "ติดป้ายระดับและแบ่งข้อมูล"},
    {"id": "P4", "name": "4 · Model Training", "name_th": "ฝึกแบบจำลอง"},
    {"id": "P5", "name": "5 · Evaluation", "name_th": "ประเมินผล"},
    {"id": "P6", "name": "6 · Deployment & Retrain", "name_th": "ใช้งานจริงและฝึกซ้ำ"},
]

STEPS: list[dict] = [
    # ======================================================================= P0
    {
        "id": "00", "phase": "P0",
        "title": "Project setup & environment check",
        "title_th": "เตรียมโครงสร้างโปรเจกต์และตรวจสภาพแวดล้อม",
        "module": "steps.step00_setup",
        "objective": "Verify Python, packages, GPU and disk space; create the data/ and models/ folder "
                     "tree with a note in each folder describing what data belongs there.",
        "methods": ["importlib version checks", "torch.cuda GPU probe", "folder scaffolding"],
        "inputs": [],
        "depends_on": [],
        "outputs": ["pipeline/outputs/reports/step00.json", "data/ + models/ folder tree"],
        "baseline": {},
    },
    # ======================================================================= P1
    {
        "id": "01", "phase": "P1",
        "title": "Data inventory & manifest",
        "title_th": "สำรวจและทำบัญชีรายการภาพ",
        "module": "steps.step01_data_inventory",
        "objective": "Scan all image sources, check readability/resolution, remove exact duplicates "
                     "(hash), and write one manifest.csv describing every image.",
        "methods": ["file hashing (duplicate detection)", "image header read", "per-source statistics"],
        "inputs": [
            {"label": "CoralWatch images", "type": "images", "path": "data/raw/coralwatch", "min": 1,
             "required": True, "why": "Primary training source used in the document."},
            {"label": "Field survey photos", "type": "images", "path": "data/raw/field", "min": 1,
             "required": False, "why": "Document lists field data as 'in progress'; needed for Thai-sea generalisation."},
            {"label": "Website feedback images", "type": "images", "path": "data/raw/feedback", "min": 1,
             "required": False, "why": "Document lists feedback as 'in progress'; feeds the retrain loop."},
        ],
        "depends_on": ["00"],
        "outputs": ["pipeline/outputs/step01/manifest.csv", "per-source counts & resolution stats"],
        "baseline": {"Sources": "CoralWatch = used · Field = in progress · Feedback = in progress"},
    },
    # ======================================================================= P2
    {
        "id": "02a", "phase": "P2",
        "title": "DCP - Dark Channel Prior dehazing",
        "title_th": "ลดหมอก/ความขุ่นด้วย DCP",
        "module": "steps.step02a_dcp",
        "objective": "Remove haze/turbidity using the Dark Channel Prior with guided-filter refinement.",
        "methods": ["Dark channel (He et al., 2009)", "atmospheric light estimation", "guided filter"],
        "inputs": [], "depends_on": ["01"],
        "outputs": ["before/after samples", "transmission maps"],
        "baseline": {},
    },
    {
        "id": "02b", "phase": "P2",
        "title": "CLAHE - local contrast enhancement",
        "title_th": "เพิ่มความคมชัดเฉพาะส่วนด้วย CLAHE",
        "module": "steps.step02b_clahe",
        "objective": "Increase local contrast on the L channel (CIELAB) without shifting hue.",
        "methods": ["CLAHE on L* channel", "clip-limit / tile-grid tuning"],
        "inputs": [], "depends_on": ["01"],
        "outputs": ["before/after samples", "histograms"],
        "baseline": {},
    },
    {
        "id": "02c", "phase": "P2",
        "title": "White Patch - colour correction",
        "title_th": "แก้สีเพี้ยนด้วย White Patch",
        "module": "steps.step02c_white_patch",
        "objective": "Remove the blue/green water cast by scaling each channel to a bright reference.",
        "methods": ["robust White Patch (percentile)", "per-channel gain"],
        "inputs": [], "depends_on": ["01"],
        "outputs": ["before/after samples", "per-channel gains"],
        "baseline": {},
    },
    {
        "id": "02d", "phase": "P2",
        "title": "Enhancement order comparison (ΔE2000)",
        "title_th": "เปรียบเทียบลำดับการปรับภาพทั้ง 6 แบบด้วย ΔE",
        "module": "steps.step02d_order_compare",
        "objective": "Compare all 6 orders of DCP/CLAHE/WP against colour-true references with "
                     "CIEDE2000; pick the order with the lowest ΔE.",
        "methods": ["CIEDE2000 colour difference", "6 permutations", "moderate vs severe turbidity groups"],
        "inputs": [
            {"label": "Moderate-turbidity image/reference pairs", "type": "images",
             "path": "data/enhancement/moderate/references", "min": 1, "required": True,
             "why": "ΔE needs a colour-true reference for each underwater image."},
            {"label": "Severe-turbidity image/reference pairs", "type": "images",
             "path": "data/enhancement/severe/references", "min": 1, "required": True,
             "why": "Document reports ΔE separately for severe turbidity."},
        ],
        "depends_on": ["02a", "02b", "02c"],
        "outputs": ["ΔE table per order and group", "best order -> params"],
        "baseline": {"Best order": "DCP → CLAHE → WP", "ΔE moderate": 16.7, "ΔE severe": 17.4},
    },
    {
        "id": "02e", "phase": "P2",
        "title": "Apply enhancement to dataset",
        "title_th": "ปรับภาพทั้งชุดข้อมูลด้วยลำดับที่ดีที่สุด",
        "module": "steps.step02e_apply_enhancement",
        "objective": "Create the enhanced copy of every image (needed for Exp 2 / Exp 4).",
        "methods": ["batch processing", "cache by file hash"],
        "inputs": [], "depends_on": ["01", "02d"],
        "outputs": ["data/processed/enhanced/"],
        "baseline": {},
    },
    # ======================================================================= P3
    {
        "id": "03a", "phase": "P3",
        "title": "Bleaching grade labelling",
        "title_th": "ติดป้ายระดับการฟอกขาว (Grade 0–4)",
        "module": "steps.step03a_labels",
        "objective": "Validate labels and convert bleached-area % to Grade 0–4 "
                     "(<1%, 1–10%, >10–50%, >50–90%, >90%); report class balance.",
        "methods": ["DMCR guideline (Innis et al., 2021)", "CoralWatch Coral Health Chart (Siebeck et al., 2006)",
                    "inter-annotator agreement (if 2+ annotators)"],
        "inputs": [
            {"label": "Label file labels.csv", "type": "file", "path": "data/labels/labels.csv", "required": True,
             "why": "Grade per colony image; columns path, bleach_percent and/or grade."},
        ],
        "depends_on": ["01"],
        "outputs": ["validated labels", "class distribution chart"],
        "baseline": {"Grade scale": "G0 <1% · G1 1–10% · G2 11–50% · G3 51–90% · G4 >90%"},
    },
    {
        "id": "03b", "phase": "P3",
        "title": "Train / holdout split",
        "title_th": "แบ่งข้อมูล Train / Holdout (คงที่ตลอด)",
        "module": "steps.step03b_split",
        "objective": "Stratified split into a FIXED holdout set (never used for training or retraining) "
                     "and a training pool for 5-fold CV.",
        "methods": ["stratified split", "fixed seed", "5-fold stratified CV indices"],
        "inputs": [], "depends_on": ["03a"],
        "outputs": ["train.csv", "holdout.csv", "folds.csv"],
        "baseline": {},
    },
    # ======================================================================= P4
    {
        "id": "04a", "phase": "P4",
        "title": "Detector dataset preparation",
        "title_th": "เตรียมชุดข้อมูลสำหรับตรวจจับกอปะการัง",
        "module": "steps.step04a_detector_data",
        "objective": "Validate YOLO annotations (1A binary / 1B 7 growth forms) and write data.yaml.",
        "methods": ["YOLO format validation", "class statistics", "box size statistics"],
        "inputs": [
            {"label": "Detector images", "type": "images", "path": "data/detector/images", "min": 1,
             "required": True, "why": "Images with colony bounding boxes for Model 1."},
            {"label": "Detector YOLO labels", "type": "glob", "path": "data/detector/labels", "pattern": "**/*.txt",
             "min": 1, "required": True, "why": "Bounding-box annotations (class cx cy w h)."},
        ],
        "depends_on": ["01"],
        "outputs": ["data/detector/data.yaml", "annotation statistics"],
        "baseline": {},
    },
    {
        "id": "04b", "phase": "P4",
        "title": "Model 1 - YOLO26s colony detector",
        "title_th": "ฝึก Model 1: YOLO26s ตรวจจับกอปะการัง",
        "module": "steps.step04b_train_detector",
        "objective": "Train YOLO26s for colony detection (1A binary, 1B 7 growth forms - used on website).",
        "methods": ["YOLO26s transfer learning", "Ultralytics training", "P / R / mAP50 / mAP50-95"],
        "inputs": [], "depends_on": ["04a"],
        "outputs": ["models/detector/yolo26s_1a.pt", "models/detector/yolo26s_1b.pt"],
        "baseline": {"1A Binary (P/R/mAP50/mAP50-95)": "82.2 / 66.8 / 74.1 / 56.81",
                     "1B 7 forms (P/R/mAP50/mAP50-95)": "86.1 / 65.8 / 73.0 / 60.8"},
    },
    {
        "id": "04c", "phase": "P4",
        "title": "Automatic colony cropping",
        "title_th": "Crop กอปะการังอัตโนมัติ",
        "module": "steps.step04c_crop",
        "objective": "Run the detector on labelled images and crop each colony (with padding) for Model 2.",
        "methods": ["YOLO inference", "padding", "letterbox 300×300"],
        "inputs": [
            {"label": "Trained detector weights", "type": "glob", "path": "models/detector", "pattern": "*.pt",
             "min": 1, "required": True, "why": "Crops are produced by Model 1."},
        ],
        "depends_on": ["04b", "03a"],
        "outputs": ["data/crops/"],
        "baseline": {},
    },
    {
        "id": "04d", "phase": "P4",
        "title": "Model 2 - Grade classifier (2×2 experiments)",
        "title_th": "ฝึก Model 2: จำแนกระดับ (การทดลอง 2×2)",
        "module": "steps.step04d_train_classifier",
        "objective": "Train VGG16 and EfficientNet-B3 on original vs enhanced crops (Exp 1–4), "
                     "5-fold CV, epoch selection by QWK.",
        "methods": ["ImageNet transfer learning", "AdamW lr 3e-5", "label smoothing 0.10",
                    "letterbox 300×300", "5-fold CV"],
        "inputs": [], "depends_on": ["03b", "04c"],
        "outputs": ["models/classifier/exp1..exp4", "models/classifier/current.json"],
        "baseline": {"Exp 1 VGG16 + original": "Acc 75.52 · mAP 62.94±6.76 · F1 71.52",
                     "Exp 2 VGG16 + enhanced": "Acc 73.18 · mAP 63.72±4.70 · F1 69.36",
                     "Exp 3 EffNet-B3 + original ⭐": "Acc 76.41 · mAP 71.15±4.78 · F1 74.70",
                     "Exp 4 EffNet-B3 + enhanced": "Acc 76.30 · mAP 65.85±6.99 · F1 73.30"},
    },
    # ======================================================================= P5
    {
        "id": "05a", "phase": "P5",
        "title": "Holdout metrics",
        "title_th": "วัดผลบนชุด Holdout",
        "module": "steps.step05a_metrics",
        "objective": "Accuracy, macro-F1, QWK, macro-AP on the fixed holdout; check the ≥70% target.",
        "methods": ["accuracy", "macro-F1", "Quadratic Weighted Kappa", "macro-AP", "bootstrap 95% CI"],
        "inputs": [], "depends_on": ["04d"],
        "outputs": ["metrics table", "per-class report"],
        "baseline": {"Target": "Holdout accuracy ≥ 70%"},
    },
    {
        "id": "05b", "phase": "P5",
        "title": "Confusion matrix & error analysis",
        "title_th": "Confusion Matrix และวิเคราะห์ข้อผิดพลาด",
        "module": "steps.step05b_confusion",
        "objective": "Find which grades are confused and how far off (adjacent vs distant errors).",
        "methods": ["normalised confusion matrix", "adjacent-grade error rate"],
        "inputs": [], "depends_on": ["05a"],
        "outputs": ["confusion matrix figure", "error list"],
        "baseline": {"Known confusion": "G1→G0 39.7% · G2→G3 40.0%"},
    },
    {
        "id": "05c", "phase": "P5",
        "title": "Grad-CAM explainability",
        "title_th": "Grad-CAM อธิบายการตัดสินใจของแบบจำลอง",
        "module": "steps.step05c_gradcam",
        "objective": "Verify the model attends to the coral colony, not background or the colour chart.",
        "methods": ["Grad-CAM", "attention-inside-colony ratio"],
        "inputs": [], "depends_on": ["04d"],
        "outputs": ["heatmap gallery"],
        "baseline": {},
    },
    # ======================================================================= P6
    {
        "id": "06a", "phase": "P6",
        "title": "End-to-end inference pipeline",
        "title_th": "Pipeline ใช้งานจริง: ภาพ → ตรวจจับ → จำแนก → Grad-CAM",
        "module": "steps.step06a_inference",
        "objective": "Upload image → (enhance) → detect → crop → classify → Grad-CAM → record.",
        "methods": ["model chaining", "train/inference preprocessing consistency check"],
        "inputs": [
            {"label": "Classifier registry current.json", "type": "file", "path": "models/classifier/current.json",
             "required": True, "why": "Points to the promoted classifier checkpoint."},
        ],
        "depends_on": ["04b", "04d"],
        "outputs": ["prediction JSON + heatmaps"],
        "baseline": {},
    },
    {
        "id": "06b", "phase": "P6",
        "title": "Website & API",
        "title_th": "เว็บไซต์และ API",
        "module": "steps.step06b_web",
        "objective": "FastAPI + React: Predict Now, Wizard (SAM), feedback, expert review, admin.",
        "methods": ["FastAPI", "React 18 + Vite", "PBKDF2 + CAPTCHA + Google Sign-in"],
        "inputs": [], "depends_on": ["06a"],
        "outputs": ["running web service"],
        "baseline": {},
    },
    {
        "id": "06c", "phase": "P6",
        "title": "Weekly retrain loop",
        "title_th": "วงจรฝึกซ้ำรายสัปดาห์",
        "module": "steps.step06c_retrain",
        "objective": "Every week, if ≥10 new expert-verified items: retrain (5-fold), compare QWK on the "
                     "fixed holdout, promote only if better.",
        "methods": ["QWK model comparison", "expert verification gate", "fixed holdout"],
        "inputs": [], "depends_on": ["06b"],
        "outputs": ["new checkpoint (if better)", "retrain log"],
        "baseline": {"Rule": "weekly · ≥10 verified items · promote if QWK improves"},
    },
]

# ---------------------------------------------------------------------------
# Known limitations listed in section 7 of the workflow document.
# The progress page shows them with the step that addresses each one.
# ---------------------------------------------------------------------------
LIMITATIONS = [
    {"issue": "Inference images do not match training images: Predict Now enhanced images before "
              "Exp 3, but Exp 3 was trained on ORIGINAL images.",
     "plan": "Step 06a records the preprocessing used in training and applies the same at inference.",
     "step": "06a"},
    {"issue": "Grade confusion: G1 predicted as G0 (39.7%), G2 predicted as G3 (40.0%).",
     "plan": "Step 03a reports class balance and sets collection targets for G1/G2; 05b tracks these errors.",
     "step": "03a"},
    {"issue": "Single data source: only CoralWatch; field data and web feedback still missing.",
     "plan": "Step 01 inventories every source and flags missing ones on this page.",
     "step": "01"},
]


def get_step(step_id: str) -> dict:
    """Return the registry entry for ``step_id`` (raises KeyError if unknown)."""
    for s in STEPS:
        if s["id"] == step_id:
            return s
    raise KeyError(f"unknown step id: {step_id}. Known: {[s['id'] for s in STEPS]}")
