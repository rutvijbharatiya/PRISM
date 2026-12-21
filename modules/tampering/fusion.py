WEIGHTS = {
    "metadata": 1.0,
    # Add future signals here (e.g., "trufor": 0.45, "ela": 0.2, "noise": 0.15, "copy_move": 0.1, "stamp": 0.1)
}
INFO_ONLY_FLAGS = {"no_exif_metadata"}


def _verdict(score: int):
    if score >= 65:
        return "TAMPERED"
    if score >= 30:
        return "SUSPICIOUS"
    return "CLEAN"


def fuse_results(quality: dict, signals: dict, doc_type: str = "passport", rois: dict | None = None):
    total_weight = 0.0
    weighted_sum = 0.0
    reasons = []

    for name, data in signals.items():
        if not isinstance(data, dict) or "score" not in data:
            continue
        weight = WEIGHTS.get(name, 0.0)
        if weight <= 0:
            continue
        total_weight += weight
        weighted_sum += weight * float(data["score"])

        for flag in data.get("flags", []):
            if flag not in INFO_ONLY_FLAGS:
                reasons.append(f"[{name}] {flag}")

    tampering_score = round((weighted_sum / total_weight) * 100) if total_weight > 0 else 0

    return {
        "status": "ok",
        "doc_type": doc_type,
        "mode": "cpu_fallback",
        "tampering_score": tampering_score,
        "verdict": _verdict(tampering_score),
        "warnings": list(quality.get("warnings", [])),
        "reasons": reasons,
        "region_scores": {},
        "overlay_path": None,
        "quality": quality,
        "signals": signals,
    }
