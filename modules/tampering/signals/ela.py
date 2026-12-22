import json, sys, cv2
import numpy as np
from pathlib import Path

ELA_QUALITY = 90
HEATMAP_MAX_DIFF = 12.0
GRID_ROWS = 6
GRID_COLS = 8


def check_ela(file_path: str | Path, is_jpeg: bool = True):
    if not is_jpeg:
        return {
            "score": None,
            "reliable": False,
            "heatmap": None,
            "flags": ["skipped_lossless_format"],
        }

    orig = cv2.imread(str(file_path))
    _, enc = cv2.imencode(".jpg", orig, [cv2.IMWRITE_JPEG_QUALITY, ELA_QUALITY])
    resaved = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    diff = cv2.absdiff(orig, resaved).mean(axis=2).astype(np.float32)

    heatmap = np.clip(diff / HEATMAP_MAX_DIFF, 0.0, 1.0)

    grid = cv2.resize(diff, (GRID_COLS, GRID_ROWS), interpolation=cv2.INTER_AREA)
    med = float(np.median(grid))
    mad = float(np.median(np.abs(grid - med)))
    peak = float(grid.max())

    spike_ratio = (peak - med) / (mad + 0.25)
    score = round(float(np.clip((spike_ratio - 2.5) / 5.0, 0.0, 1.0)), 2)

    flags = []
    if score >= 0.6:
        flags.append(f"ela_local_anomaly (peak={peak:.1f}, median={med:.1f})")
    elif score >= 0.3:
        flags.append(f"ela_moderate_variance (peak={peak:.1f}, median={med:.1f})")

    return {
        "score": score,
        "reliable": True,
        "peak_diff": round(peak, 2),
        "median_diff": round(med, 2),
        "heatmap": heatmap,
        "flags": flags,
    }


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python3 modules/tampering/signals/ela.py <image_path>", file=sys.stderr)
        sys.exit(2)
    is_jpg = Path(sys.argv[1]).suffix.lower() in {".jpg", ".jpeg", ".jpe", ".jfif"}
    res = check_ela(sys.argv[1], is_jpeg=is_jpg)
    res["heatmap"] = f"array{res['heatmap'].shape}" if res["heatmap"] is not None else None
    print(json.dumps(res, indent=2))
