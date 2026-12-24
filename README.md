# PRISM — AI-Based Fake Identity & Document Screening System

**PRISM** is a multi-stage desktop screening platform built for **Indian passport verification** at border checkpoints (Problem Statement **P8**). It combines OCR/MRZ parsing, ICAO Doc 9303 mathematical & watchlist validation, multi-signal tampering forensics, and live facial liveness verification inside a unified operator UI (`main.py`).

## Demo Preview

> **TODO:** Replace this placeholder with your ≤3-minute demo video before submission.
> - *GitHub drag-and-drop:* Edit this file on GitHub and drag your `.mp4` here to auto-embed a playable video.
> - *YouTube / Drive link:* `[![PRISM Demo](https://img.youtube.com/vi/<VIDEO_ID>/0.jpg)](https://youtu.be/<VIDEO_ID>)`

<!-- Paste embedded video URL or clickable thumbnail link here -->

---

## Architecture & Pipeline

| Stage | Module | What It Does |
| :--- | :--- | :--- |
| **0. Preprocessing** | `modules/preprocessing/preprocess.py` | Perspective/quality preparation, LAB-space CLAHE contrast enhancement, bilateral filtering, and adaptive sharpening for OCR |
| **1. OCR & MRZ Extraction** | `modules/ocr/ocr_module.py` | Document perspective correction, PaddleOCR visual-zone extraction, optional FastMRZ parsing, and TD1/TD2/TD3 MRZ decoding |
| **2. Document Validation** | `modules/validation/validation.py` | ICAO Doc 9303 `7-3-1` check-digit math, ISO-3 country codes, date chronology, visual-vs-MRZ consistency, and local SQLite (`db/screening.db`) / optional API watchlist lookup |
| **3. Tampering Forensics** | `modules/tampering/analyzer.py` | Runs directly on the **original raw file** (preserving metadata & compression traces): EXIF/XMP/PNG metadata (`metadata.py`), JPEG Error Level Analysis (`ela.py`), HSV + ORB/RANSAC stamp checks (`stamp.py`), optional OCR baseline/font geometry (`ocr_baseline.py`), and annotated heatmap overlays (`outputs/*_overlay.png`) |
| **4. Face Verification** | `modules/face_verification/verify_face.py` | Live camera capture (`cv2`), DeepFace (`ArcFace` + RetinaFace) 1:1 cosine similarity against the passport portrait, anti-spoofing liveness check, and duplicate-identity gallery check |
| **Desktop UI** | `integration/desktop_app.py` | 5-tab CustomTkinter screening dashboard (`Upload` → `Document Scan` → `Validation` → `Tampering Check` → `Live Biometrics`) |

---

## Project Structure

```text
PRISM/
├── main.py                              # Desktop app entry point
├── config.py                            # Shared configuration
├── requirements.txt                     # Root dependencies (Python 3.13)
├── integration/
│   └── desktop_app.py                   # 5-tab CustomTkinter screening UI
├── modules/
│   ├── preprocessing/
│   │   └── preprocess.py                # Upscaling, denoising, CLAHE, sharpening
│   ├── ocr/
│   │   ├── ocr_module.py                # Perspective warp, PaddleOCR, FastMRZ, TD1–TD3
│   │   ├── requirements.txt
│   │   └── README.md
│   ├── validation/
│   │   ├── validation.py                # ICAO 9303 check digits, rules, SQLite/API watchlist
│   │   ├── requirements.txt
│   │   └── README.md
│   ├── tampering/
│   │   ├── analyzer.py                  # Quality gate & parallel tampering orchestrator
│   │   ├── fusion.py                    # Weighted scoring, ROI mapping, heatmap overlay
│   │   ├── model_client.py              # Optional Colab TruFor GPU client (w/ fallback)
│   │   ├── signals/
│   │   │   ├── metadata.py              # EXIF / XMP / PNG chunk editor detection
│   │   │   ├── ela.py                   # JPEG Error Level Analysis + grid outlier score
│   │   │   ├── stamp.py                 # HSV ink mask + ORB/RANSAC template matching
│   │   │   └── ocr_baseline.py          # OCR line-tilt & inline font consistency check
│   │   ├── requirements.txt
│   │   ├── README.md
│   │   └── TODO
│   └── face_verification/
│       └── verify_face.py               # DeepFace ArcFace + anti-spoofing + gallery check
├── datasets/
│   └── indian_passports/
│       ├── positive/                    # 10 synthetic specimens (valid TD3 MRZ)
│       ├── dummy/                       # 10 synthetic specimens (corrupted MRZ)
│       └── README.md
├── tests/
│   ├── test_document_face_verification.py
│   ├── test_indian_passport_ocr.py
│   ├── test_module1_2.py
│   ├── test_multidoc_tampering.py
│   └── test_passport_validation_scope.py
├── outputs/                             # Generated overlays & runtime artifacts (gitignored)
└── samples/                             # Optional local sample files
```

---

## Quick Start (Run Locally)

PRISM uses **Python 3.13** because `paddlepaddle` wheels are currently published through Python 3.13 (`< 3.14`).

```bash
python3.13 -m venv .venv-paddle
source .venv-paddle/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python main.py
```

- **Camera UI note:** Live face capture uses `cv2.imshow` via GUI-enabled `opencv-python` (included in `requirements.txt`). If `opencv-python-headless` was installed previously, run `pip uninstall -y opencv-python-headless` first.
- **Run automated unit tests:**
  ```bash
  python -m unittest discover -s tests -v
  ```

---

## Optional: Deep Forgery Localization via TruFor (Google Colab GPU)

Out of the box, PRISM runs all local CPU forensics (`metadata`, `ela`, `stamp`, `ocr_baseline`) with zero external services. To enable **TruFor** (Transformer + *Noiseprint++* pixel-level forgery localization on a T4 GPU):

1. Open the PRISM TruFor Colab Notebook:  
   **[Open TruFor Server in Google Colab](https://colab.research.google.com/drive/1_LaZ48BHRT_2RmFrIJ4UbHpFaRJEl0TK?usp=sharing)**
2. Set **Runtime → Change runtime type → `T4 GPU`** and run the cell.
3. Copy the printed tunnel URL (`TRUFOR_URL = https://....trycloudflare.com`) and export it before launching PRISM:

```bash
export TRUFOR_URL="https://<your-active-subdomain>.trycloudflare.com"
python main.py
```

> **Automatic fallback:** If `TRUFOR_URL` is unset, expired, or unreachable, `model_client.py` times out cleanly after 15s and falls back to `"mode": "cpu_fallback"` without interrupting screening. *(TruFor pretrained weights are used for nonprofit/research demonstration purposes.)*

---

## Optional Configuration

- **Watchlist API (Module 2):** Defaults to local `db/screening.db`, or configure `WATCHLIST_API_URL`, `WATCHLIST_API_TOKEN`, and `WATCHLIST_API_TIMEOUT` (see `modules/validation/README.md`).
- **Duplicate Face Gallery (Module 4):** Empty by default; enrolled reference images can be placed under `db/registered_passports/` only with permission.

---

## Test Fixtures & Scope Limitations

- `datasets/indian_passports/positive/` — 10 synthetic specimen Indian passports with valid ICAO TD3 MRZ check digits.
- `datasets/indian_passports/dummy/` — 10 synthetic specimen Indian passports with intentionally corrupted MRZ check digits.
- All included datasets are **visibly marked `SPECIMEN`** and contain no real government records or PII.
- Passing automated validation checks structural format, check digits, and consistency; it does not connect to live government immigration registries or perform physical e-Passport NFC/PKI chip verification.
