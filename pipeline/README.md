# A2-CBS · Step-by-Step Pipeline

ระบบนี้แตกกระบวนการทั้งหมดใน [A2-CBS_System_Workflow.md](../A2-CBS_System_Workflow.md) ออกเป็นขั้นตอนย่อย
**1 ขั้นตอน = 1 ไฟล์ .py** โดยมีคอมเมนต์ทุกส่วน, ปรับพารามิเตอร์ได้จากไฟล์เดียว และมีหน้า HTML แสดงความคืบหน้าโดยอัตโนมัติ

This folder rebuilds the A2-CBS process **one small step at a time**. Each step is one commented Python file,
every tunable value lives in `params.yaml`, and `progress.html` is regenerated after every run for presentations.

## Quick start (รันจากโฟลเดอร์โปรเจกต์)

```powershell
python pipeline/run_pipeline.py --list          # ดูทุกขั้นตอนและสถานะ
python pipeline/run_pipeline.py --step 00       # รันทีละขั้นตอน
python pipeline/run_pipeline.py --progress      # สร้างหน้า progress.html ใหม่
python pipeline/run_pipeline.py --step 00 --set step00.min_free_disk_gb=5   # จูนค่าโดยไม่ต้องแก้ไฟล์
```

แต่ละขั้นตอนรันเดี่ยว ๆ ได้ด้วย เช่น `python pipeline/steps/step00_setup.py`
จากนั้นเปิด `pipeline/progress.html` ในเบราว์เซอร์

## Folder layout (โครงสร้าง)

```
pipeline/
  params.yaml                  ค่าพารามิเตอร์ทั้งหมด (จูนที่นี่ที่เดียว)
  run_pipeline.py              ตัวควบคุม: --list / --step / --all / --progress / --set
  common/
    config.py                  โหลด params.yaml + --set overrides + resolve paths
    registry.py                แผนที่ขั้นตอนทั้งหมด (ตามเอกสาร) + ข้อมูลที่แต่ละขั้นต้องใช้
    status.py                  คำนวณสถานะ Done/Ready/Blocked/Waiting/Planned + หาข้อมูลที่ขาด
    report.py                  บันทึกผลแต่ละขั้น -> outputs/reports/stepXX.json
    runner.py                  รันขั้นตอนแบบมาตรฐาน (log, report, อัปเดต progress)
    utils.py                   logger, นับรูป, JSON
  steps/
    step00_setup.py            ขั้นตอนที่ 00 (สร้างแล้ว)
    ...                        ขั้นตอนถัดไปจะถูกเพิ่มทีละไฟล์
  progress/
    template.html              แม่แบบหน้า Dashboard
    build_progress_page.py     สร้าง progress.html จากสถานะจริงของโปรเจกต์
  outputs/                     (สร้างอัตโนมัติ) reports/, logs/, ผลลัพธ์ของแต่ละขั้น
  progress.html                (สร้างอัตโนมัติ) หน้า Dashboard สำหรับนำเสนอ
```

## Tools: ดึงข้อมูล CoralWatch

`tools/fetch_coralwatch.py` ดึงภาพปะการังพร้อมคะแนนสีจาก CoralWatch ผ่าน JSON API สาธารณะของ BioCollect แล้วบันทึกลง `data/raw/coralwatch/` ซึ่งเป็นโฟลเดอร์ input ของ Step 01 ค่าตั้งต้นอยู่ใน `params.yaml` ในหัวข้อ `coralwatch_fetch`

```powershell
python pipeline/tools/fetch_coralwatch.py --country Thailand --dry-run
```

```powershell
python pipeline/tools/fetch_coralwatch.py --country Thailand --coral-type "Branching corals" --coral-type "Plate corals"
```

| ไฟล์ที่ได้ | เนื้อหา |
|---|---|
| `data/raw/coralwatch/images/` | ภาพที่ดาวน์โหลด (ชื่อไฟล์ = documentId ไม่มีภาพซ้ำ) |
| `data/raw/coralwatch/coralwatch_observations.csv` | 1 แถวต่อ 1 กอ×ภาพ: สถานที่, วันที่, ชนิด, `cw_lightest`/`cw_darkest`/`cw_average`, `provisional_grade`, licence, ผู้บันทึก |
| `data/labels/coralwatch_provisional_labels.csv` | `path, grade, cw_average, annotator` ในรูปแบบของ Step 03 |
| `data/raw/coralwatch/api_cache/` | เก็บผลจาก API ไว้ รันซ้ำแล้วจะทำต่อจากเดิมโดยไม่ต้องดึงใหม่ |

**ข้อควรระวัง:**
- คะแนนของ CoralWatch คือคะแนนสีตาม Coral Health Chart ระดับ 1–6 ไม่ใช่ G0–G4 (สัดส่วนการฟอกขาวของกอ) ค่า `provisional_grade` แปลงจากคะแนนเฉลี่ยด้วยค่า `thresholds` ใน params.yaml จึงเป็นแค่ป้ายเบื้องต้น ผู้เชี่ยวชาญต้องยืนยันก่อนนำไปรวมใน `labels.csv`
- ภาพหนึ่งภาพมักมีปะการังหลายกอ แต่ CoralWatch ไม่ได้บอกว่าคะแนนเป็นของกอไหน ต้องระบุกอเองหรือใช้ Step 04c (crop) ช่วย
- ภาพส่วนใหญ่ใช้สัญญาอนุญาต CC BY 4.0 ต้องให้เครดิตผู้ถ่ายตามคอลัมน์ `recorded_by` และ `record_url`

## Tools: ภาพปะการังฟอกขาวจากชุดข้อมูลสาธารณะ (เพิ่ม G3–G4)

`tools/fetch_external_bleached.py` ดาวน์โหลดเฉพาะคลาส "bleached" จาก Hugging Face (ไม่ต้องล็อกอิน) ค่าตั้งต้นอยู่ใน `params.yaml` หัวข้อ `external_bleached`

```powershell
python pipeline/tools/fetch_external_bleached.py
```

| แหล่ง | เนื้อหา | สัญญาอนุญาต |
|---|---|---|
| `kaggle_flickr` (aneeshd27/Corals-Classification) | สำเนาชุด Kaggle "Healthy and Bleached Corals" ภาพจาก Flickr เก็บ 1 ภาพต่อ 1 รูปต้นฉบับ (ตัดภาพ augment ออก) | ลิขสิทธิ์ของแต่ละภาพบน Flickr ต่างกัน |
| `noaa_pifsc` (De129472/NOAA-PIFSC-ESD-CORAL-Bleaching-Dataset) | patch ขนาด 224×224 รอบจุดสำรวจ คลาส CORAL_BL ไม่ใช่ภาพทั้งกอ | Public domain (NOAA) |

ผลลัพธ์อยู่ที่ `data/raw/external/<source>/bleached/` และ `data/labels/external_bleached_candidates.csv`

**ข้อควรระวัง:** ชุดข้อมูลบอกแค่ว่า "ฟอกขาว" ไม่ได้บอกสัดส่วน คอลัมน์ `grade` จึงว่างไว้ให้ผู้เชี่ยวชาญกรอก ค่า `white_fraction` ใช้เรียงลำดับเท่านั้น เพราะน้ำและพื้นหลังทำให้ค่าต่ำ แม้กอนั้นจะฟอกขาวทั้งกอ

## Tools: ชุดข้อมูลสำหรับ Model 1 (YOLO26s)

`tools/fetch_detector_datasets.py` รวมชุดข้อมูลรูปทรงปะการังสาธารณะ แล้วสร้างชุดข้อมูล YOLO 2 แบบจากภาพชุดเดียวกัน ค่าตั้งต้นและตารางแปลงคลาสอยู่ใน `params.yaml` หัวข้อ `detector_datasets`

| Scheme | คลาส | ใช้กับ |
|---|---|---|
| `data/detector/binary/` | acropora (กิ่ง + โต๊ะ), other_coral | Model 1A |
| `data/detector/forms7/` | staghorn, table, brain, massive, mushroom, fan, soft | Model 1B |
| `data/detector/coral1/` | coral (คลาสเดียว ทุกกอ) | pre-train ตัวตรวจจับก่อน fine-tune 1A/1B |

**วิธีใช้:**
- **ใส่ key:** แหล่งจาก Roboflow ต้องใช้ API key ฟรี สมัครที่ roboflow.com แล้ววาง Private API Key ต่อท้าย `ROBOFLOW_API_KEY=` ในไฟล์ `.env` ที่โฟลเดอร์โปรเจกต์ (ใช้ environment variable ชื่อเดียวกันแทนก็ได้) ไฟล์ `.env` อยู่ใน `.gitignore` แล้ว ห้ามแชร์ไฟล์นี้
- **ทางเลือกที่ไม่ต้องใช้ key:** เปิดหน้า project บน Roboflow Universe กด Download Dataset แล้วเลือก format **YOLOv8** บันทึก zip เป็น `data/raw/detector_sources/<ชื่อแหล่ง>.zip` เช่น `lini_forms.zip`, `soft_hard.zip` หรือ `underwater_od.zip` (ชื่อแหล่งดูได้จาก `params.yaml`) script จะแตก zip ให้เอง ยกเว้น `lini_forms2` (LINI Coral Forms 2.0) ที่เป็น semantic segmentation ให้เลือก format **Semantic Segmentation Masks** แทน
- **ดาวน์โหลดและสร้างชุดข้อมูล:**
  ```powershell
  python pipeline/tools/fetch_detector_datasets.py
  ```
- **เพิ่ม Coralscapes:** ชุดนี้มีขนาด 5.9 GB และไม่ต้องใช้ key
  ```powershell
  python pipeline/tools/fetch_detector_datasets.py --source coralscapes
  ```
- **สร้างใหม่โดยไม่ดาวน์โหลด:** ใช้หลังแก้ map ใน params
  ```powershell
  python pipeline/tools/fetch_detector_datasets.py --build-only
  ```

แต่ละ scheme มี `data.yaml` สำหรับ Ultralytics ส่วนสรุปจำนวนภาพและกรอบต่อคลาสอยู่ที่ `data/detector/summary.json`

**ข้อควรระวัง:**
- **ตารางแปลงคลาส:** ใน `map` ของแต่ละแหล่ง ค่าอยู่ในรูป `<form7>/<binary>` และ `-` หมายถึงไม่ใช้ใน scheme นั้น เช่น foliose ไม่มีใน 7 รูปแบบ แต่ใน binary ยังนับเป็น other_coral
- **`branching` บางชุดไม่ใช่ Acropora ทั้งหมด:** ใน LINI และ Life Forms อาจมี Pocillopora ปนอยู่ จึงควรตรวจด้วยตา
- **แหล่งที่ติดป้ายไม่ครบ:** แหล่งที่ตั้ง `partial: true` ติดป้ายเฉพาะบางชนิด ระบบจึงใช้ใน forms7 เท่านั้น ไม่นำไปใช้ใน binary
- **แหล่งที่นำมาจากโปรเจกต์เก่า:** `genus_coral`, `coral_det2` และ `coral_species` คัดลอกแบบ hardlink มาจาก `Desktop/A2-CBS/datasets/coral_yolo26_two_models/_src` การแปลงสกุลเป็นรูปทรงใช้ตามสคริปต์เดิม `build_yolo26_coral_datasets.py` ส่วน `coral_species` เป็นภาพจากแคริบเบียน และ Acropora palmata (elkhorn) ถูกนับเป็น table
- **สำเนาจาก augmentation (`dedupe_copies: true`):** export จาก Roboflow มักมีสำเนา augment ของภาพเดียวกันหลายภาพ ชื่อไฟล์เป็นแบบ `<photo>_jpg.rf.<hash>` เช่น coral_generic มี 10,838 ไฟล์แต่เป็นภาพต้นฉบับแค่ 804 ภาพ ตอนสร้างชุดข้อมูล script จะนำทุกสำเนาของภาพเดียวกันไว้ใน split เดียว เพื่อไม่ให้ภาพ test รั่วเข้าไปใน train และเก็บไว้เพียงสำเนาเดียวที่มีพื้นที่ดำน้อยที่สุด ส่วน augmentation ให้ YOLO ทำเองตอนเทรน
- **`resplit: true`:** ใช้กับแหล่งที่ export มาแค่ split เดียว เช่น `coral_det2` มีแต่ test และ `genus_coral` มีแต่ train ระบบจะสุ่มแบ่ง train/val/test ใหม่ตาม `val_frac` และ `test_frac`
- **`complete_only: true`:** แหล่งที่ติดป้ายปะการังครบทุกกอ แต่บางกอไม่มีป้ายรูปทรงหรือสกุล ภาพจะเข้า forms7 หรือ binary ก็ต่อเมื่อทุกกอในภาพมีคลาสใน scheme นั้น มีสองแหล่งที่ตั้งค่านี้ไว้:
  - `soft_hard` (test-89riw/coral-wetzi): ภาพที่มีแต่ soft coral จะเข้า forms7 และ binary ภาพที่มี `hard_coral` ปนจะเข้า coral1 อย่างเดียว ภาพทั้งหมดอยู่ใน train และถูกยืดเป็น 640×640
  - `underwater_od` (prasadmlenthusiast/underwater-object-detection-s3er4): ทุกภาพเข้า binary แต่เข้า forms7 เฉพาะภาพที่มีแต่ soft coral ส่วน Dead Coral ไม่นับเป็นปะการัง
- **Coralscapes:** แปลงพื้นที่สีของแต่ละคลาสเป็นกรอบ กอที่อยู่ติดกันจึงอาจรวมเป็นกรอบเดียว
- **แหล่งที่ดาวน์โหลดเอง:** `coral_generic` (coral-hdkpp/coral-zxygq) มีคลาสเดียว จึงใช้กับ coral1 เท่านั้น ส่วน `coral_health` (for-work-bu6kl/coral-vwaqq) มีคลาส bleach/dead/healthy/stress ใช้กับ coral1 และตัดกรอบเป็นภาพย่อยไว้ที่ `data/crops/roboflow_health/<split>/<class>/` สำหรับ Model 2 ภาพถูกยืดเป็น 640×640 (สัดส่วนเพี้ยน) และชุด train มีภาพ augment 3 เวอร์ชันต่อภาพต้นฉบับ ป้ายสถานะสุขภาพยังไม่ผ่านการตรวจจากผู้เชี่ยวชาญ
- **สัญญาอนุญาต:** Roboflow เป็น CC BY 4.0 ต้องให้เครดิตแต่ละ project ส่วน Coralscapes เป็น Apache-2.0

## Tools: ให้ AI ช่วยคัดรูปทรง (forms7) ก่อนให้คนตรวจ

`tools/prelabel_forms.py` เสนอรูปทรงให้กรอบปะการังที่แหล่งข้อมูลไม่ได้บอกรูปทรงไว้ เช่น Acropora หรือ Pocillopora โดยใช้โมเดลสองตัวที่ทำงานแยกกัน:
- **YOLO26s 7 คลาสตัวเดิม:** `models/detector/morph7_old_best.pt` รันกับภาพเต็ม
- **BioCLIP (zero-shot):** ให้คะแนน crop ของแต่ละกรอบเทียบกับข้อความบรรยายแต่ละรูปทรง

ทั้งสองต้องติดตั้ง `ultralytics` และ `open_clip_torch` ข้อควรระวัง: pip อาจอัปเกรด torch เป็นรุ่น CPU ระหว่างติดตั้ง ถ้าเกิดขึ้นให้ติดตั้ง `torch==2.5.1` รุ่น cu121 กลับคืน

```powershell
python pipeline/tools/prelabel_forms.py                 # รันโมเดลทั้งสองแล้วแยก crop ลงโฟลเดอร์
python pipeline/tools/prelabel_forms.py --apply-review  # อ่านผลที่คนย้ายไว้ แล้วเขียน pseudo_forms
python pipeline/tools/fetch_detector_datasets.py --build-only
```

**วิธีตรวจ:** crop ทั้งหมดอยู่ใน `data/review/forms7_prelabel/`
- **`auto/<form>/`:** โมเดลทั้งสองเห็นตรงกัน
- **`check/<guess>/`:** โมเดลไม่แน่ใจ โฟลเดอร์ตั้งชื่อตามที่ BioCLIP ทาย
- **`ok/<form>/`:** ย้าย crop ที่ถูกต้องมาไว้ที่นี่
- **`ok/_reject/`:** สำหรับ crop ที่ไม่ใช่ปะการังหรือไม่ใช่ 7 รูปทรง

**ค่าเริ่มต้น:** `use_auto: false` คือใช้เฉพาะ crop ใน `ok/` ส่วน `auto/` ยังไม่นับ เพราะจากการสุ่มดูพบว่าโมเดลผิดบ่อย (หนอนพัด, ภาพโครงปะการังในพิพิธภัณฑ์, ปะการังไฟ)

**เงื่อนไขที่ใช้คัด:**
- **ครบทุกกอ:** ภาพจะเข้า forms7 ต่อเมื่อทุกกอในภาพมีรูปทรงแล้ว
- **คลาสนอก 7 รูปทรง:** ข้ามภาพที่มีคลาสใน `not_forms7` เช่น foliose, encrusting, Montipora
- **แหล่งที่ไม่ใช้:** ข้าม `coral_generic` และ `coral_health`
- **เฉพาะ train:** ทำเฉพาะ split train ส่วน val/test ยังคงเป็นป้ายจากคนเท่านั้น

## Tools: คัดชุด forms7 (forms7_curated)

`tools/curate_forms7.py` อ่าน `data/detector/forms7` แล้วเขียนชุดใหม่ที่ `data/detector/forms7_curated` ภาพเป็น hardlink และไม่แก้ไขชุด forms7 เดิม ตั้งค่าได้ใน `params.yaml` หัวข้อ `curate_forms7`

1. **เก็บภาพละหนึ่งสำเนา:** export จาก Roboflow มีภาพ augment ของภาพต้นฉบับเดียวกันหลายสำเนา ชื่อไฟล์เป็นแบบ `<photo>_jpg.rf.<hash>` (coral_species มีราว 9 สำเนาต่อภาพ) และสำเนาเหล่านี้กระจายอยู่ทั้ง train, val และ test ซึ่งทำให้ภาพ test รั่วเข้าไปในชุด train เครื่องมือนี้จะเก็บไว้ภาพละหนึ่งสำเนาใน split เดียว
2. **เก็บเฉพาะภาพถ่ายจริง:** ใช้กับภาพที่มี massive หรือ brain โดยตัดภาพที่มีพื้นที่ดำเกิน `max_black` (ช่อง cutout, มุมดำจากการหมุนภาพ, ตัวอย่างบนพื้นดำ) และภาพที่ความอิ่มสีต่ำกว่า `min_saturation` (ภาพโครงปะการังสีเทา) ก่อนหน้านี้เคยลองใช้ BioCLIP ให้คะแนนว่าเป็นภาพจริงหรือไม่ แต่แยกไม่ได้ จึงเลิกใช้
3. **จำกัดจำนวน (`cap`):** ตัดภาพแบบสุ่มเฉพาะภาพที่มีแต่คลาสที่ถูกจำกัด ภาพที่มีคลาสหายากอยู่ด้วยจะไม่ถูกตัด
4. **แบ่ง split ใหม่ (`split_ratio`):** แบ่งเป็น 70/15/15 ตามภาพต้นฉบับ โดยกระจายตามคลาสที่หายากที่สุดในแต่ละภาพ แล้วจึงทำ augmentation เฉพาะ train (`augment_to: {soft: 300, fan: 200}`) ภาพใน val และ test จึงไม่มีสำเนาอยู่ใน train
5. **ปะการังอ่อนจากโปรเจกต์เก่า:** รวมสำเนาซ้ำให้เหลือภาพเดียว แล้วทำ augmentation เฉพาะชุด train ให้ได้ `soft.train_target` ภาพ ส่วน val และ test ใช้ภาพต้นฉบับเท่านั้น

```powershell
python pipeline/tools/curate_forms7.py
```

## How a step is written (วิธีเขียนขั้นตอนใหม่)

```python
STEP_ID = "01"

def run(params, report, log):
    cfg = params.section("step01")          # ค่าจาก params.yaml
    report.check("ชื่อการตรวจ", ok, "รายละเอียด")
    report.metric("n_images", 123)
    report.need("สิ่งที่ขาด", "ที่อยู่", "เหตุผล", "วิธีแก้", "blocker")
    return None                              # None = ให้ระบบตัดสินสถานะจาก checks เอง
```

## Roadmap (ตามเอกสาร)

| Phase | Steps |
|---|---|
| 0 Setup | 00 environment & folders |
| 1 Data collection | 01 data inventory & manifest |
| 2 Enhancement | 02a DCP · 02b CLAHE · 02c White Patch · 02d ΔE order comparison · 02e apply to dataset |
| 3 Labelling | 03a grade labels · 03b fixed train/holdout split |
| 4 Training | 04a detector data · 04b YOLO26s · 04c colony crops · 04d classifier 2×2 experiments |
| 5 Evaluation | 05a holdout metrics · 05b confusion matrix · 05c Grad-CAM |
| 6 Deployment | 06a inference pipeline · 06b website/API · 06c weekly retrain |
