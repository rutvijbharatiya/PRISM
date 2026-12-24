# Module 3 — Tampering Detection (`modules/tampering/`)

Hybrid document-tampering detector combining **TruFor** (Colab T4 GPU) with local CPU forensics (`metadata`, `ela`, `stamp`) and ROI-mapped heatmap overlays (`outputs/*_overlay.png`).

---

## ⚠️ Important: Updating `TRUFOR_URL`

Google Colab sessions are temporary—every time the Colab runtime restarts, **`trycloudflare.com` generates a new URL**.

Before running in GPU mode, always set `TRUFOR_URL` to the latest URL printed by your Colab notebook:

```bash
export TRUFOR_URL="https://<your-current-subdomain>.trycloudflare.com"
```

Or pass it directly in Python:

```python
analyze_document("datasets/indian_passports/positive/passport_01.png", trufor_url="https://<your-current-subdomain>.trycloudflare.com")
```

> **Fallback behavior:** If `TRUFOR_URL` is unset, expired, or Colab disconnects, `model_client.py` times out cleanly after 15s and switches to `"mode": "cpu_fallback"` (ELA + metadata + stamp) without crashing.

---

## Quick Start (Local)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r modules/tampering/requirements.txt

# Optional: enable TruFor GPU inference
export TRUFOR_URL="https://<your-current-subdomain>.trycloudflare.com"

# Run on an image (or pass optional stamp templates after the image path)
python3 modules/tampering/analyzer.py datasets/indian_passports/positive/passport_01.png
```

---

## Integration Contract (`integration/`)

```python
import sys
sys.path.insert(0, "modules/tampering")
from analyzer import analyze_document

result = analyze_document(
    file_path="datasets/indian_passports/positive/passport_01.png",  # MUST be original raw uploaded file
    doc_type="passport",                        # Indian passport
    rois=None,                                  # optional Module 1 boxes: {"photo": [x1,y1,x2,y2], ...}
    stamp_templates=None,                       # optional list of genuine stamp image paths
    require_stamp=False,
    trufor_url=None,                            # defaults to TRUFOR_URL env var
)
```

### Returned Dict (Consumed by `integration/`)
- **Accepted (`status == "ok"`):**
  - `tampering_score`: `0–100` integer for the overall risk aggregator
  - `verdict`: `"CLEAN"` (`< 30`), `"SUSPICIOUS"` (`30–64`), or `"TAMPERED"` (`>= 65`)
  - `mode`: `"gpu_trufor"` or `"cpu_fallback"`
  - `overlay_path`: path to generated `outputs/<stem>_overlay.png` for the UI
  - `region_scores`: per-ROI score dict (`{name: 0.0..1.0}`) when `rois` is provided
  - `reasons` / `warnings`: plain-English flags for the officer dashboard
- PRISM's desktop app sends Indian passports to the forensic module. Stamp analysis runs for passports; unavailable forensic evidence is reported as `UNAVAILABLE`.
- JPEG, PNG, and WebP uploads are accepted.
- **Rejected (`status == "rejected"`):** unreadable, missing, tiny (`< 200px`), or unsupported image file (`tampering_score: None`, `reason`, `message`). JPEG, PNG, and WebP are supported.

> **Note for `modules/preprocessing/` & `integration/`:** Always pass the **original raw uploaded file** to `analyze_document()`—never a perspective-warped or re-saved copy, which strips EXIF/XMP metadata and destroys JPEG DCT and noise traces.

---

## Google Colab TruFor Server Setup (T4 GPU)

1. Open [Google Colab](https://colab.research.google.com) → **Runtime → Change runtime type → `T4 GPU`**.
2. Paste and run this single setup cell:

```python
import os, re, subprocess, time, urllib.request
from pathlib import Path

os.chdir("/content")
if not Path("/content/TruFor").exists():
    subprocess.run(["git", "clone", "-q", "https://github.com/grip-unina/TruFor.git"], check=True)

td = Path("/content/TruFor/test_docker")
if not (td / "weights/trufor.pth.tar").exists():
    subprocess.run(["wget", "-q", "-c", "https://www.grip.unina.it/download/prog/TruFor/TruFor_weights.zip"], cwd=td, check=True)
    subprocess.run(["unzip", "-q", "-o", "TruFor_weights.zip"], cwd=td, check=True)
    (td / "TruFor_weights.zip").unlink(missing_ok=True)

subprocess.run(["pip", "install", "-q", "yacs", "timm", "fastapi", "uvicorn", "python-multipart"], check=True)

if not Path("/usr/local/bin/cloudflared").exists():
    subprocess.run(["wget", "-q", "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64", "-O", "/usr/local/bin/cloudflared"], check=True)
    subprocess.run(["chmod", "+x", "/usr/local/bin/cloudflared"], check=True)

server_code = '''import base64, io, os, sys
import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse

SRC_DIR = os.path.dirname(os.path.realpath(__file__))
sys.path.insert(0, SRC_DIR)

from config import _C as config
from models.cmx.builder_np_conf import myEncoderDecoder as confcmx

os.chdir(SRC_DIR)
config.defrost()
config.merge_from_file("trufor.yaml")
config.freeze()

device = "cuda:0" if torch.cuda.is_available() else "cpu"
ckpt = torch.load(config.TEST.MODEL_FILE, map_location=device, weights_only=False)
model = confcmx(cfg=config)
model.load_state_dict(ckpt["state_dict"])
model.to(device).eval()

MAX_SIDE = 1536
app = FastAPI()

@app.get("/health")
def health():
    return {"status": "ok", "device": device}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    raw = await file.read()
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    w, h = img.size
    if max(w, h) > MAX_SIDE:
        scale = MAX_SIDE / max(w, h)
        img = img.resize((int(w * scale), int(h * scale)), Image.Resampling.BILINEAR)

    arr = np.array(img)
    rgb = (torch.tensor(arr.transpose(2, 0, 1), dtype=torch.float32) / 256.0).unsqueeze(0).to(device)

    with torch.no_grad():
        pred, conf, det, _ = model(rgb)
        hmap = F.softmax(pred.squeeze(0), dim=0)[1].cpu().numpy()
        score = float(torch.sigmoid(det).item()) if det is not None else float(np.percentile(hmap, 99))
        confidence = float(torch.sigmoid(conf.squeeze(0)[0]).mean().item()) if conf is not None else None

    buf = io.BytesIO()
    Image.fromarray(np.clip(hmap * 255, 0, 255).astype(np.uint8)).save(buf, format="PNG")
    return JSONResponse({
        "score": round(score, 4),
        "confidence": round(confidence, 4) if confidence is not None else None,
        "width": img.size[0],
        "height": img.size[1],
        "heatmap_b64": base64.b64encode(buf.getvalue()).decode("ascii"),
    })
'''
(td / "src/server.py").write_text(server_code)

subprocess.run(["pkill", "-f", "uvicorn server:app"], stderr=subprocess.DEVNULL)
subprocess.run(["pkill", "-f", "cloudflared tunnel"], stderr=subprocess.DEVNULL)

uvicorn_proc = subprocess.Popen(
    ["uvicorn", "server:app", "--host", "127.0.0.1", "--port", "8000"],
    cwd=td / "src",
    stdout=open("/tmp/uvicorn.log", "w"),
    stderr=subprocess.STDOUT,
)

for _ in range(45):
    if uvicorn_proc.poll() is not None:
        raise RuntimeError("Uvicorn exited:\n" + Path("/tmp/uvicorn.log").read_text())
    try:
        with urllib.request.urlopen("http://127.0.0.1:8000/health", timeout=1) as r:
            print("Server ready:", r.read().decode())
            break
    except Exception:
        time.sleep(1)
else:
    raise RuntimeError("Server timed out:\n" + Path("/tmp/uvicorn.log").read_text())

tunnel_proc = subprocess.Popen(
    ["cloudflared", "tunnel", "--url", "http://127.0.0.1:8000"],
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
)
for line in tunnel_proc.stdout:
    m = re.search(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com", line)
    if m:
        print("TRUFOR_URL =", m.group(0))
        break
```

3. Copy the printed `TRUFOR_URL = https://....trycloudflare.com` and export it locally before running. *(TruFor pretrained weights are for nonprofit/research use only.)*
