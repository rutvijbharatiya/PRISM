import json, sys, cv2
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any
from PIL import Image, UnidentifiedImageError
try:
    from .fusion import fuse_results
    from .model_client import check_trufor
    from .signals.ela import check_ela
    from .signals.metadata import check_metadata
    from .signals.stamp import check_stamp
except ImportError:  # Support direct script execution from this module folder.
    from fusion import fuse_results
    from model_client import check_trufor
    from signals.ela import check_ela
    from signals.metadata import check_metadata
    from signals.stamp import check_stamp

SUPPORTED_FORMATS = {"JPEG", "PNG", "WEBP"}
HARD_MIN_SIDE_PX = 200
SOFT_MIN_SHORT_SIDE_PX = 600
SOFT_MIN_LONG_SIDE_PX = 900
BLUR_LAPLACIAN_THRESHOLD = 60.0

def _compute_blur_score(image: Image.Image):
    gray = np.asarray(image.convert("L"), dtype=np.uint8)
    return round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 2)


def _format_matches_extension(detected_format: str, suffix: str):
    ext = suffix.lower()
    if detected_format == "JPEG":
        return ext in {".jpg", ".jpeg", ".jpe", ".jfif"}
    if detected_format == "PNG":
        return ext == ".png"
    if detected_format == "WEBP":
        return ext == ".webp"
    return False


def _reject(path: str, reason: str, message: str, **extra: Any):
    result: dict[str, Any] = {
        "accepted": False,
        "status": "rejected",
        "reason": reason,
        "message": message,
        "file_path": path,
        "format": None,
        "is_lossy": None,
        "is_jpeg": None,
        "width": None,
        "height": None,
        "mode": None,
        "file_size_bytes": None,
        "blur_score": None,
        "warnings": [],
    }
    result.update(extra)
    return result


def check_image_quality(file_path: str | Path):
    path = Path(file_path)
    path_str = str(path)

    if not path.exists() or not path.is_file():
        return _reject(path_str, "file_not_found", f"File does not exist: {path_str}")

    file_size = path.stat().st_size
    if file_size == 0:
        return _reject(
            path_str,
            "empty_file",
            "File is empty (0 bytes).",
            file_size_bytes=0,
        )

    try:
        with Image.open(path) as img:
            detected_format = (img.format or "").upper()
            if detected_format not in SUPPORTED_FORMATS:
                return _reject(
                    path_str,
                    "unsupported_format",
                    f"Unsupported image format: {detected_format or 'unknown'}. "
                    f"Supported: {', '.join(sorted(SUPPORTED_FORMATS))}.",
                    format=detected_format or None,
                    file_size_bytes=file_size,
                )
            img.verify()
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError):
        return _reject(
            path_str,
            "unreadable_file",
            "File is corrupted or not a valid JPEG/PNG image.",
            file_size_bytes=file_size,
        )

    try:
        with Image.open(path) as img:
            detected_format = (img.format or "").upper()
            img.load()
            width, height = img.size
            mode = img.mode

            if min(width, height) < HARD_MIN_SIDE_PX:
                return _reject(
                    path_str,
                    "resolution_too_low",
                    f"Image is too small ({width}x{height}); minimum short side is {HARD_MIN_SIDE_PX}px.",
                    format=detected_format,
                    is_lossy=detected_format == "JPEG",
                    is_jpeg=detected_format == "JPEG",
                    width=width,
                    height=height,
                    mode=mode,
                    file_size_bytes=file_size,
                )

            warnings: list[str] = []
            is_jpeg = detected_format == "JPEG"
            is_lossy = detected_format in {"JPEG", "WEBP"}
            if not is_lossy:
                warnings.append("lossless_format_ela_unreliable")
            elif not is_jpeg:
                warnings.append("ela_unreliable_format")

            if path.suffix and not _format_matches_extension(detected_format, path.suffix):
                warnings.append(
                    f"extension_format_mismatch (ext={path.suffix.lower()}, actual={detected_format})"
                )

            if min(width, height) < SOFT_MIN_SHORT_SIDE_PX or max(width, height) < SOFT_MIN_LONG_SIDE_PX:
                warnings.append("low_resolution")

            blur_score = _compute_blur_score(img)
            if blur_score < BLUR_LAPLACIAN_THRESHOLD:
                warnings.append("blurry_image")
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError):
        return _reject(
            path_str,
            "unreadable_file",
            "Image pixel data could not be decoded.",
            file_size_bytes=file_size,
        )

    return {
        "accepted": True,
        "status": "ok",
        "reason": None,
        "message": "Image passed quality checks.",
        "file_path": path_str,
        "format": detected_format,
        "is_lossy": is_lossy,
        "is_jpeg": is_jpeg,
        "width": width,
        "height": height,
        "mode": mode,
        "file_size_bytes": file_size,
        "blur_score": blur_score,
        "warnings": warnings,
    }

# NOTE: Pass the original raw uploaded file (never Module 0's warped/re-saved copy),
# because warping/re-encoding strips EXIF/XMP and destroys JPEG DCT & noise traces.
# If Module 0 warps a photo before Module 1 OCR, pass the warp matrix so ROIs/heatmaps align.
def analyze_document(
    file_path: str | Path,
    doc_type: str = "passport",
    rois: dict | None = None,
    stamp_templates: list[str | Path] | None = None,
    require_stamp: bool = False,
    trufor_url: str | None = None,
    document_type: str | None = None,
):
    doc_type = str(document_type or doc_type or "UNKNOWN").upper()
    quality = check_image_quality(file_path)
    if not quality["accepted"]:
        return {
            "status": "rejected",
            "doc_type": doc_type,
            "reason": quality["reason"],
            "message": quality["message"],
            "tampering_score": None,
            "verdict": None,
            "quality": quality,
            "signals": {},
        }

    stamp_roi = rois.get("stamp") if isinstance(rois, dict) else None
    stamp_expected = doc_type == "PASSPORT"
    max_workers = 4 if stamp_expected else 3
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        f_meta = pool.submit(check_metadata, file_path, is_jpeg=quality.get("is_jpeg", False))
        f_ela = pool.submit(check_ela, file_path, is_jpeg=quality.get("is_jpeg", False))
        f_trufor = pool.submit(check_trufor, file_path, trufor_url)

        signals = {
            "trufor": f_trufor.result(),
            "metadata": f_meta.result(),
            "ela": f_ela.result(),
        }
        if stamp_expected:
            signals["stamp"] = check_stamp(
                file_path, stamp_templates, stamp_roi, require_stamp
            )
        else:
            signals["stamp"] = {
                "score": None,
                "available": False,
                "stamp_bbox": None,
                "flags": ["stamp_check_skipped_for_document_type"],
            }
    return fuse_results(quality, signals, doc_type=doc_type, rois=rois)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 modules/tampering/analyzer.py <image_path> [stamp_template ...]", file=sys.stderr)
        sys.exit(2)
    print(json.dumps(analyze_document(sys.argv[1], stamp_templates=sys.argv[2:] or None), indent=2))
