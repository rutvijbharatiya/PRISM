import json, sys, cv2
import numpy as np
from pathlib import Path

# Typical immigration stamp ink hues in OpenCV HSV (H: 0..179, S: 0..255, V: 0..255)
INK_HSV_RANGES = (
    ((90, 45, 35), (145, 255, 240)),   # blue / violet / purple ink
    ((0, 55, 40), (12, 255, 240)),     # red ink (low wrap)
    ((165, 55, 40), (179, 255, 240)),  # red ink (high wrap)
)
MIN_INK_PIXELS = 400
MIN_INLIERS_GENUINE = 20
MIN_INLIERS_SUSPICIOUS = 14


def _detect_stamp_region(bgr: np.ndarray):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for lo, hi in INK_HSV_RANGES:
        mask |= cv2.inRange(hsv, np.array(lo, dtype=np.uint8), np.array(hi, dtype=np.uint8))

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))

    if int(cv2.countNonZero(mask)) < MIN_INK_PIXELS:
        return None, 0

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, 0

    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < MIN_INK_PIXELS:
        return None, 0

    x, y, w, h = cv2.boundingRect(largest)
    pad = 20
    x1 = max(0, x - pad)
    y1 = max(0, y - pad)
    x2 = min(bgr.shape[1], x + w + pad)
    y2 = min(bgr.shape[0], y + h + pad)
    return [x1, y1, x2, y2], int(cv2.countNonZero(mask[y1:y2, x1:x2]))


def _match_orb_ransac(crop_gray: np.ndarray, tpl_gray: np.ndarray):
    orb = cv2.ORB_create(nfeatures=800)
    kp1, des1 = orb.detectAndCompute(crop_gray, None)
    kp2, des2 = orb.detectAndCompute(tpl_gray, None)
    if des1 is None or des2 is None or len(kp1) < 8 or len(kp2) < 8:
        return 0

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    matches = matcher.knnMatch(des1, des2, k=2)
    good = [m for pair in matches if len(pair) == 2 for m, n in [pair] if m.distance < 0.75 * n.distance]
    if len(good) < 4:
        return 0

    src_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    _, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
    return int(mask.sum()) if mask is not None else 0


def check_stamp(
    file_path: str | Path,
    template_paths: list[str | Path] | None = None,
    roi: list[int] | None = None,
    require_stamp: bool = False,
):
    templates = [Path(p) for p in (template_paths or []) if Path(p).is_file()]
    if not templates:
        return {
            "score": None,
            "matched_template": None,
            "inliers": 0,
            "stamp_bbox": None,
            "flags": ["skipped_no_templates"],
        }

    bgr = cv2.imread(str(file_path))
    if roi and len(roi) == 4:
        x1, y1, x2, y2 = [int(v) for v in roi]
        sub = bgr[max(0, y1):min(bgr.shape[0], y2), max(0, x1):min(bgr.shape[1], x2)]
        bbox, ink_px = _detect_stamp_region(sub)
        if bbox:
            bbox = [bbox[0] + max(0, x1), bbox[1] + max(0, y1), bbox[2] + max(0, x1), bbox[3] + max(0, y1)]
        else:
            bbox = [max(0, x1), max(0, y1), min(bgr.shape[1], x2), min(bgr.shape[0], y2)]
    else:
        bbox, ink_px = _detect_stamp_region(bgr)

    if not bbox or ink_px < MIN_INK_PIXELS:
        score = 0.8 if require_stamp else 0.0
        flag = "missing_expected_stamp" if require_stamp else "no_stamp_detected"
        return {
            "score": score,
            "matched_template": None,
            "inliers": 0,
            "stamp_bbox": None,
            "flags": [flag],
        }

    x1, y1, x2, y2 = bbox
    crop_gray = cv2.cvtColor(bgr[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)

    best_inliers = 0
    best_tpl = None
    for tpl_path in templates:
        tpl_gray = cv2.imread(str(tpl_path), cv2.IMREAD_GRAYSCALE)
        if tpl_gray is None:
            continue
        inliers = _match_orb_ransac(crop_gray, tpl_gray)
        if inliers > best_inliers:
            best_inliers = inliers
            best_tpl = tpl_path.name

    flags = []
    if best_inliers >= MIN_INLIERS_GENUINE:
        score = 0.0
    elif best_inliers >= MIN_INLIERS_SUSPICIOUS:
        score = 0.45
        flags.append(f"weak_stamp_match (inliers={best_inliers}, template={best_tpl})")
    else:
        score = 0.85
        flags.append(f"stamp_forgery_suspected (inliers={best_inliers})")

    return {
        "score": score,
        "matched_template": best_tpl if best_inliers >= MIN_INLIERS_SUSPICIOUS else None,
        "inliers": best_inliers,
        "stamp_bbox": bbox,
        "flags": flags,
    }


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python3 modules/tampering/signals/stamp.py <image_path> [template1 ...]", file=sys.stderr)
        sys.exit(2)
    print(json.dumps(check_stamp(sys.argv[1], sys.argv[2:] or None), indent=2))
