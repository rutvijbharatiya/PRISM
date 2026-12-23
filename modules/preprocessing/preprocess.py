import json
import sys
from pathlib import Path
import cv2
import numpy as np
from typing import Union


BASE = Path(__file__).resolve().parent
REPO_ROOT = BASE.parents[1]
IN_DIR = REPO_ROOT / "samples" / "passports"
OUT_DIR = REPO_ROOT / "outputs" / "preprocessing"
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def read_image(path: Path):
    # Handle paths with spaces or non-ASCII chars
    return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)


def save_image(path: Path, img: np.ndarray):
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise IOError(f"Could not encode {path}")
    buf.tofile(str(path))


def sharpness(img: np.ndarray) -> float:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def enhance(img: np.ndarray, sharpen_threshold: float = 120.0) -> np.ndarray:
    if img.shape[1] < 1500:
        scale = 1500 / img.shape[1]
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    img = cv2.bilateralFilter(img, 5, 30, 30)

    # Work only on luminance so document colors stay intact
    l, a, b = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2LAB))
    l = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8)).apply(l)

    if sharpness(img) < sharpen_threshold:
        blurred = cv2.GaussianBlur(l, (0, 0), 2.0)
        l = cv2.addWeighted(l, 1.6, blurred, -0.6, 0)

    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)

def process(path: Union[str, Path], sharpen_threshold: float = 120.0) -> dict:
    src = Path(path)
    img = read_image(src)
    if img is None:
        return {"status": "error", "source_path": str(src), "message": "Unreadable image"}

    before = round(sharpness(img), 2)
    result = enhance(img, sharpen_threshold=sharpen_threshold)
    after = round(sharpness(result), 2)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{src.stem}_clear.png"
    save_image(out, result)

    return {
        "status": "ok",
        "source_path": str(src),
        "output_path": str(out),
        "width": result.shape[1],
        "height": result.shape[0],
        "sharpness_before": before,
        "sharpness_after": after,
        "sharpened": before < sharpen_threshold,
    }


def main():
    if len(sys.argv) > 1:
        files = [Path(p) for p in sys.argv[1:]]
    else:
        IN_DIR.mkdir(parents=True, exist_ok=True)
        files = sorted(p for p in IN_DIR.iterdir() if p.suffix.lower() in EXTS)

    if not files:
        print(f"No images found in {IN_DIR}")
        return

    for f in files:
        if f.is_file():
            print(json.dumps(process(f), indent=2))
        else:
            print(f"[SKIP] Missing file: {f}")


if __name__ == "__main__":
    main()
