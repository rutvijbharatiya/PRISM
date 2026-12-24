import cv2
import numpy as np
from pathlib import Path

WEIGHTS = {
    "trufor": 0.50,
    "ela": 0.25,
    "metadata": 0.15,
    "stamp": 0.10,
}
INFO_ONLY_FLAGS = {
    "no_exif_metadata",
    "skipped_lossless_format",
    "skipped_no_templates",
    "no_stamp_detected",
    "trufor_url_not_set",
}
OUTPUTS_DIR = Path(__file__).resolve().parents[2] / "outputs"


def _verdict(score: int):
    if score >= 65:
        return "TAMPERED"
    if score >= 30:
        return "SUSPICIOUS"
    return "CLEAN"


def _score_rois(heatmap: np.ndarray | None, rois: dict | None):
    if heatmap is None or not rois:
        return {}
    hmap = cv2.GaussianBlur(heatmap.astype(np.float32), (9, 9), 0)
    h, w = hmap.shape[:2]
    scores = {}
    for name, box in rois.items():
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            continue
        x1, y1, x2, y2 = [int(v) for v in box]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 <= x1 or y2 <= y1:
            continue
        patch = hmap[y1:y2, x1:x2]
        scores[name] = round(float(np.percentile(patch, 95)), 2)
    return scores


def _save_overlay(
    image_path: str,
    heatmap: np.ndarray | None,
    rois: dict | None,
    region_scores: dict,
    stamp_signal: dict | None,
):
    bgr = cv2.imread(image_path)
    if bgr is None:
        return None

    h, w = bgr.shape[:2]
    if heatmap is not None:
        hmap = cv2.resize(heatmap.astype(np.float32), (w, h)) if heatmap.shape[:2] != (h, w) else heatmap
        hmap = cv2.GaussianBlur(hmap, (9, 9), 0)
        color_map = cv2.applyColorMap(np.clip(hmap * 255, 0, 255).astype(np.uint8), cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(bgr, 0.65, color_map, 0.35, 0)
    else:
        overlay = bgr.copy()

    if rois:
        for name, box in rois.items():
            if not isinstance(box, (list, tuple)) or len(box) != 4:
                continue
            x1, y1, x2, y2 = [int(v) for v in box]
            r_score = region_scores.get(name, 0.0)
            color = (0, 0, 255) if r_score >= 0.40 else (0, 165, 255) if r_score >= 0.30 else (0, 180, 0)
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
            cv2.putText(overlay, f"{name}: {r_score:.2f}", (x1, max(16, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

    if isinstance(stamp_signal, dict) and stamp_signal.get("stamp_bbox"):
        x1, y1, x2, y2 = [int(v) for v in stamp_signal["stamp_bbox"]]
        s_score = stamp_signal.get("score") or 0.0
        color = (0, 0, 255) if s_score >= 0.45 else (0, 180, 0)
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, 2)
        cv2.putText(overlay, f"stamp: {s_score:.2f}", (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUTS_DIR / f"{Path(image_path).stem}_overlay.png"
    cv2.imwrite(str(out_path), overlay)
    return str(out_path)


def fuse_results(quality: dict, signals: dict, doc_type: str = "passport", rois: dict | None = None):
    total_weight = 0.0
    weighted_sum = 0.0
    reasons = []

    trufor_hmap = signals.get("trufor", {}).pop("heatmap", None) if isinstance(signals.get("trufor"), dict) else None
    ela_hmap = signals.get("ela", {}).pop("heatmap", None) if isinstance(signals.get("ela"), dict) else None
    if trufor_hmap is not None and ela_hmap is not None:
        t_resized = cv2.resize(trufor_hmap.astype(np.float32), (ela_hmap.shape[1], ela_hmap.shape[0]))
        heatmap = np.maximum(t_resized, ela_hmap * 0.75)
    else:
        heatmap = trufor_hmap if trufor_hmap is not None else ela_hmap

    for name, data in signals.items():
        if not isinstance(data, dict) or data.get("score") is None:
            continue
        weight = WEIGHTS.get(name, 0.0)
        if weight <= 0:
            continue
        total_weight += weight
        weighted_sum += weight * float(data["score"])

        for flag in data.get("flags", []):
            if flag not in INFO_ONLY_FLAGS and not flag.startswith("trufor_unavailable"):
                reasons.append(f"[{name}] {flag}")

    has_forensic_signal = any(
        name in {"trufor", "ela", "stamp"}
        and isinstance(data, dict)
        and data.get("score") is not None
        for name, data in signals.items()
    )
    metadata_score = signals.get("metadata", {}).get("score") if isinstance(signals.get("metadata"), dict) else None
    if not has_forensic_signal and (metadata_score is None or float(metadata_score) <= 0):
        # A metadata scan that found no edit markers is not enough evidence to
        # clear a lossless image when ELA, TruFor, and stamp analysis are absent.
        total_weight = 0.0
        weighted_sum = 0.0

    region_scores = _score_rois(heatmap, rois)
    for region, r_score in region_scores.items():
        if r_score >= 0.40:
            reasons.append(f"[roi] suspicious activity in '{region}' ({r_score:.2f})")

    overlay_path = _save_overlay(quality["file_path"], heatmap, rois, region_scores, signals.get("stamp"))
    tampering_score = round((weighted_sum / total_weight) * 100) if total_weight > 0 else None
    mode = "gpu_trufor" if trufor_hmap is not None else "cpu_fallback"

    return {
        "status": "ok",
        "doc_type": doc_type,
        "mode": mode,
        "tampering_score": tampering_score,
        "verdict": _verdict(tampering_score) if tampering_score is not None else "UNAVAILABLE",
        "warnings": list(quality.get("warnings", [])),
        "reasons": reasons,
        "region_scores": region_scores,
        "overlay_path": overlay_path,
        "quality": quality,
        "signals": signals,
    }
