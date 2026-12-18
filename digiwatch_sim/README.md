# DigiWatch CLI Simulator (CLIP-UIE — Winning Model)

โปรแกรมจำลองแบบ standalone ของงานวิจัย **DigiWatch** (*Ecological Informatics*, Vol. 100, 104159, Dec 2026, DOI: `10.1016/j.ecoinf.2026.104159`) โดยใช้เฉพาะโมเดลที่ชนะเลิศ (**CLIP-UIE**) ตามโค้ดและค่าสีต้นฉบับจาก [MahmoudElMezain/DigiWatch](https://github.com/MahmoudElMezain/DigiWatch)

## ขั้นตอนการทำงาน (ตรงตามเปเปอร์)
1. แปลงภาพเป็น `RGB` และย่อตรงเป็น `512 × 512` ด้วย **Lanczos** (ไม่ใส่ padding)
2. ตัดแพตช์ `256 × 256` แบบซ้อนทับ:
   - `--stride 64` (**25 แพตช์**, อันดับ 1 ในเปเปอร์: F1 `0.895`, Acc `96.32%`, MAE `17.35%`)
   - `--stride 128` (**9 แพตช์**, อันดับ 2: F1 `0.885`, ไม่ต่างกันอย่างมีนัยสำคัญ $p_{\text{Holm}}=0.0952$ และเร็วกว่า ~2.8 เท่า)
3. รัน **CLIP-UIE** (SR3 Diffusion, default `2000` steps) บนแต่ละแพตช์ แล้วต่อภาพกลับด้วย **ค่าเฉลี่ยเลขคณิต (arithmetic mean)**
4. จับคู่สี CoralWatch 24 เฉด (`B/C/D/E` × `1–6`) แบบ 2 ขั้นตอนใน **RGB Euclidean ($L_2$)** ระดับ `1 × 1` พิกเซล (Eq. 5–7)
5. คำนวณเปอร์เซ็นต์การฟอกขาวจากเฉด `1–3` (Eq. 8), จัดกลุ่ม `bleached` (`> 50%`) / `healthy` (`≤ 50%`), และแปลงเทียบเป็น **A2-CBS Grade 0–4**

---

## 1. ดาวน์โหลด Weight ของ CLIP-UIE (~391 MB)
ไม่ต้องโหลด Learned Prompt (ใช้เฉพาะ `denoise_fn.*` ใน `I6480000_E3008_gen.pth`)

```powershell
# วิธี A: โหลดอัตโนมัติ (ต้องมี gdown)
python -m pip install gdown
python digiwatch_sim/download_weights.py
```

หรือ **วิธี B:** ดาวน์โหลดไฟล์ `I6480000_E3008_gen.pth` จาก [Google Drive ของ OUCVisionGroup/CLIP-UIE](https://drive.google.com/drive/folders/190-6QlKtPKBcG1fxSlXLMKop2exzgGkM?usp=sharing) มาวางที่:
`digiwatch_sim/weights/CLIP-UIE.pth` แล้วตรวจความถูกต้องด้วย:
```powershell
python digiwatch_sim/download_weights.py --verify
```

---

## 2. ตัวอย่างการใช้งาน

```powershell
# 1) รันแบบ RAW baseline (ไม่รัน CLIP-UIE — ใช้ทดสอบไว ๆ และเทียบผล)
python digiwatch_sim/run_sim.py path\to\image.jpg --skip-dehaze --mask-mode full

# 2) รัน CLIP-UIE แบบเร็วขึ้น (stride 128 = 9 แพตช์, fp16 บน RTX 4060) + ใช้ YOLO26s ที่มีอยู่แล้ว
python digiwatch_sim/run_sim.py path\to\image.jpg --stride 128 --fp16 --mask-mode yolo-union

# 3) รัน CLIP-UIE เป๊ะตามเปเปอร์ (stride 64 = 25 แพตช์, 2000 steps) + mask PNG
python digiwatch_sim/run_sim.py path\to\image.jpg --mask path\to\mask.png

# 4) ประเมินรายกอปะการังจาก YOLO26s (แยกผลทีละกล่อง)
python digiwatch_sim/run_sim.py path\to\folder --stride 128 --fp16 --mask-mode yolo-each

# 5) กำหนดกรอบสี่เหลี่ยมเองบนภาพ 512x512
python digiwatch_sim/run_sim.py path\to\image.jpg --skip-dehaze --mask-mode bbox --bbox 100,100,400,400
```

> **หมายเหตุเรื่องความเร็วบน RTX 4060 (8 GB):** CLIP-UIE ใช้ DDPM `2000` steps ต่อแพตช์ แนะนำเริ่มทดสอบด้วย `--canvas-size 256 --fp16` (1 แพตช์) หรือ `--stride 128 --fp16` (9 แพตช์) ก่อนขยับไป `--stride 64` (25 แพตช์) และอาจลองเพิ่ม `--batch-size 2` หรือ `4` หาก VRAM เหลือพอ

## 3. ไฟล์ผลลัพธ์ (ใน `digiwatch_sim/outputs/`)
- `<name>_enhanced.png` — ภาพ `512 × 512` หลังผ่าน CLIP-UIE (หรือภาพ raw)
- `<name>_matched.png` — ภาพจับคู่สี CoralWatch ระดับพิกเซล
- `<name>_comparison.png` — ภาพเปรียบเทียบ 4 ช่อง + กราฟแท่งสัดส่วนเฉดสี 1–6
- `results.json` และ `results.csv` — ตารางสรุปค่า `%` ฟอกขาว, `status`, `a2cbs_grade`, `dominant_series`, จำนวนพิกเซลแต่ละเฉด และเวลาที่ใช้
