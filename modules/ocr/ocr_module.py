
import re
from pathlib import Path
from statistics import mean
from typing import Any

import cv2
import numpy as np


_paddle_reader: Any = None
_paddle_attempted = False
_fastmrz_reader: Any = None
_fastmrz_attempted = False


# --------------------------------------------------
# OCR INITIALIZATION
# --------------------------------------------------

def _get_paddle_reader() -> Any:
    global _paddle_reader, _paddle_attempted

    if _paddle_attempted:
        return _paddle_reader

    _paddle_attempted = True

    try:
        from paddleocr import PaddleOCR

        _paddle_reader = PaddleOCR(
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            enable_mkldnn=False
        )
        print("[OCR] PaddleOCR initialized successfully.")

    except Exception as exc:
        print(f"[OCR] PaddleOCR initialization failed: {exc}")

    return _paddle_reader


def _get_fastmrz_reader() -> Any:
    global _fastmrz_reader, _fastmrz_attempted

    if _fastmrz_attempted:
        return _fastmrz_reader

    _fastmrz_attempted = True

    try:
        from fastmrz import FastMRZ
        _fastmrz_reader = FastMRZ()

    except Exception as exc:
        print(f"[MRZ] FastMRZ unavailable: {exc}")

    return _fastmrz_reader


# --------------------------------------------------
# DOCUMENT PERSPECTIVE CORRECTION
# --------------------------------------------------

def _warp_document(image: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    edges = cv2.Canny(
        cv2.GaussianBlur(gray, (5, 5), 0),
        50,
        150
    )

    contours, _ = cv2.findContours(
        edges,
        cv2.RETR_LIST,
        cv2.CHAIN_APPROX_SIMPLE
    )

    for contour in sorted(
        contours,
        key=cv2.contourArea,
        reverse=True
    )[:12]:

        if cv2.contourArea(contour) < height * width * 0.20:
            continue

        perimeter = cv2.arcLength(contour, True)
        polygon = cv2.approxPolyDP(
            contour, 0.02 * perimeter, True
        )

        if len(polygon) != 4:
            continue

        points = polygon.reshape(4, 2).astype("float32")
        sums = points.sum(axis=1)
        differences = np.diff(points, axis=1).reshape(-1)

        ordered = np.array([
            points[np.argmin(sums)],
            points[np.argmin(differences)],
            points[np.argmax(sums)],
            points[np.argmax(differences)]
        ], dtype="float32")

        top_left, top_right, bottom_right, bottom_left = ordered

        target_width = int(max(
            np.linalg.norm(bottom_right - bottom_left),
            np.linalg.norm(top_right - top_left)
        ))

        target_height = int(max(
            np.linalg.norm(top_right - bottom_right),
            np.linalg.norm(top_left - bottom_left)
        ))

        if target_width < 2 or target_height < 2:
            continue

        destination = np.array([
            [0, 0],
            [target_width - 1, 0],
            [target_width - 1, target_height - 1],
            [0, target_height - 1]
        ], dtype="float32")

        transform = cv2.getPerspectiveTransform(
            ordered, destination
        )

        return cv2.warpPerspective(
            image, transform, (target_width, target_height)
        )

    return image


# --------------------------------------------------
# MRZ CANDIDATE DETECTION
# --------------------------------------------------

def _clean_mrz_line(line: str) -> str:
    line = re.sub(r"\s+", "", str(line)).upper()

    # Common OCR confusions in MRZ characters.
    # Do not alter digits or letters globally.
    return re.sub(r"[^A-Z0-9<]", "", line)


def _parse_mrz_lines(text: str) -> tuple[list[str], str]:
    candidates = [
        _clean_mrz_line(line)
        for line in text.splitlines()
    ]

    candidates = [
        line for line in candidates
        if len(line) >= 25 and "<" in line
    ]

    # Standard TD3 passport MRZ.
    for index in range(len(candidates) - 1):
        first = candidates[index]
        second = candidates[index + 1]

        if (
            first.startswith("P<")
            and len(first) == 44
            and len(second) == 44
        ):
            return [first, second], "TD3"

    # Recognise a possible TD3 pair even if OCR added or
    # lost characters. This is a candidate, not valid MRZ.
    for index in range(len(candidates) - 1):
        first = candidates[index]
        second = candidates[index + 1]

        if (
            first.startswith("P<")
            and 35 <= len(first) <= 60
            and 35 <= len(second) <= 60
        ):
            return [first, second], "TD3_CANDIDATE"

    # TD2: two lines of 36 characters.
    for index in range(len(candidates) - 1):
        first, second = candidates[index:index + 2]

        if len(first) == 36 and len(second) == 36:
            return [first, second], "TD2"

    # TD1: three lines of 30 characters.
    for index in range(len(candidates) - 2):
        group = candidates[index:index + 3]

        if all(len(line) == 30 for line in group):
            return group, "TD1"

    return [], "unknown"


# --------------------------------------------------
# MRZ FIELD EXTRACTION
# --------------------------------------------------

def _td3_fields(
    lines: list[str],
    allow_candidate: bool = False
) -> dict[str, Any]:
    result: dict[str, Any] = {"mrz_lines": lines, "mrz_type": "TD3"}
    if len(lines) != 2:
        return result

    first, second = lines
    if not first.startswith("P<") or len(second) < 28:
        return result
    if not allow_candidate and (
        len(first) != 44 or len(second) != 44
    ):
        return result

    name_parts = first[5:].split("<<", 1)
    surname = name_parts[0].replace("<", " ").strip()
    given_names = (
        name_parts[1].replace("<", " ").strip()
        if len(name_parts) > 1 else ""
    )
    result.update({
        "document_type": first[:1],
        "issuing_country": first[2:5],
        "surname": surname,
        "given_names": given_names,
        "full_name": " ".join(
            part for part in (given_names, surname) if part
        ).strip(),
        "doc_number": second[0:9].rstrip("<"),
        "nationality": second[10:13],
        "date_of_birth": second[13:19],
        "sex": second[20:21],
        "expiry_date": second[21:27],
        "mrz_candidate": True,
        "mrz_length_valid": (
            len(first) == 44 and len(second) == 44
        ),
    })
    if len(second) >= 44:
        result.update({
            "doc_number_check_digit": second[9],
            "date_of_birth_check_digit": second[19],
            "expiry_date_check_digit": second[27],
            "personal_number": second[28:42].rstrip("<"),
            "personal_number_check_digit": second[42],
            "composite_check_digit": second[43],
        })
    return result


def _td1_fields(lines: list[str]) -> dict[str, Any]:
    result: dict[str, Any] = {"mrz_lines": lines, "mrz_type": "TD1"}
    if len(lines) != 3 or any(len(line) != 30 for line in lines):
        return result

    first, second, third = lines
    name_parts = third.split("<<", 1)
    surname = name_parts[0].replace("<", " ").strip()
    given_names = (
        name_parts[1].replace("<", " ").strip()
        if len(name_parts) > 1 else ""
    )
    result.update({
        "document_type": first[:1],
        "issuing_country": first[2:5],
        "doc_number": first[5:14].rstrip("<"),
        "doc_number_check_digit": first[14],
        "personal_number": first[15:29].rstrip("<"),
        "personal_number_check_digit": first[29],
        "date_of_birth": second[0:6],
        "date_of_birth_check_digit": second[6],
        "sex": second[7],
        "expiry_date": second[8:14],
        "expiry_date_check_digit": second[14],
        "nationality": second[15:18],
        "surname": surname,
        "given_names": given_names,
        "full_name": " ".join(
            part for part in (given_names, surname) if part
        ).strip(),
        "composite_check_digit": second[29],
        "mrz_candidate": True,
        "mrz_length_valid": True,
    })
    return result


def _td2_fields(lines: list[str]) -> dict[str, Any]:
    result: dict[str, Any] = {"mrz_lines": lines, "mrz_type": "TD2"}
    if len(lines) != 2 or any(len(line) != 36 for line in lines):
        return result

    first, second = lines
    name_parts = first[5:].split("<<", 1)
    surname = name_parts[0].replace("<", " ").strip()
    given_names = (
        name_parts[1].replace("<", " ").strip()
        if len(name_parts) > 1 else ""
    )
    result.update({
        "document_type": first[:1],
        "issuing_country": first[2:5],
        "surname": surname,
        "given_names": given_names,
        "full_name": " ".join(
            part for part in (given_names, surname) if part
        ).strip(),
        "doc_number": second[0:9].rstrip("<"),
        "doc_number_check_digit": second[9],
        "nationality": second[10:13],
        "date_of_birth": second[13:19],
        "date_of_birth_check_digit": second[19],
        "sex": second[20],
        "expiry_date": second[21:27],
        "expiry_date_check_digit": second[27],
        "personal_number": second[28:35].rstrip("<"),
        "composite_check_digit": second[35],
        "mrz_candidate": True,
        "mrz_length_valid": True,
    })
    return result


# --------------------------------------------------
# OPTIONAL FAST MRZ
# --------------------------------------------------

def _fastmrz_fields(image_path: str) -> dict[str, Any]:
    reader = _get_fastmrz_reader()

    if reader is None:
        return {}

    try:
        parsed = reader.get_details(image_path)

        if isinstance(parsed, dict):
            return {
                str(key).strip().lower().replace(" ", "_"): value
                for key, value in parsed.items()
                if value not in (None, "")
            }

    except Exception as exc:
        print(f"[MRZ] FastMRZ extraction failed: {exc}")

    return {}


# --------------------------------------------------
# VISUAL FIELD EXTRACTION
# --------------------------------------------------

def _parse_visual_date(value: str) -> str:
    value = value.strip().upper()

    formats = (
        "%d %b %Y",
        "%d %B %Y",
        "%d-%m-%Y",
        "%d/%m/%Y",
        "%Y-%m-%d",
        "%Y%m%d",
        "%d.%m.%Y"
    )

    from datetime import datetime

    for fmt in formats:
        try:
            return datetime.strptime(value, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue

    return value


def _viz_fields_from_blocks(
    raw_blocks: list[dict[str, Any]]
) -> dict[str, str]:
    """Extract visual-zone fields using OCR text and bounding boxes.

    Passport layouts commonly place a field label above its value. OCR
    returns those as separate text regions, so text-only matching is not
    reliable. This function associates each label with the closest value
    directly below it in the same horizontal column.
    """
    fields: dict[str, str] = {}
    blocks: list[dict[str, Any]] = []

    label_pattern = re.compile(
        r"(?:nationality|date\s+of\s+birth|birth\s+date|"
        r"date\s+of\s+(?:expiry|expiration)|expiry\s+date|"
        r"expiration\s+date|date\s+of\s+issue|issue\s+date|"
        r"sex|gender|passport\s*(?:no\.?|number|#)|"
        r"passort\s*(?:n\.?|no\.?|number|#)|"
        r"document\s*(?:no\.?|number|#))",
        re.IGNORECASE,
    )

    for block in raw_blocks:
        text = re.sub(r"\s+", " ", str(block.get("text", ""))).strip()
        bbox = block.get("bbox") or []
        if not text or len(bbox) < 4:
            continue

        try:
            xs = [float(point[0]) for point in bbox]
            ys = [float(point[1]) for point in bbox]
        except (TypeError, ValueError, IndexError):
            continue

        blocks.append({
            "text": text,
            "left": min(xs),
            "right": max(xs),
            "top": min(ys),
            "bottom": max(ys),
            "width": max(xs) - min(xs),
        })

    def is_label(value: str) -> bool:
        return bool(label_pattern.search(value))

    def value_below(label: dict[str, Any], max_gap: float = 110.0) -> str | None:
        candidates: list[tuple[float, str]] = []
        label_width = max(label["width"], 1.0)

        for candidate in blocks:
            if candidate is label or is_label(candidate["text"]):
                continue

            gap = candidate["top"] - label["bottom"]
            if gap < -5 or gap > max_gap:
                continue

            overlap = max(
                0.0,
                min(label["right"], candidate["right"])
                - max(label["left"], candidate["left"]),
            )
            candidate_width = max(candidate["width"], 1.0)
            overlap_ratio = overlap / min(label_width, candidate_width)
            center_distance = abs(
                (label["left"] + label["right"]) / 2
                - (candidate["left"] + candidate["right"]) / 2
            )

            # Require meaningful horizontal alignment. The centre-distance
            # allowance handles slightly shifted OCR boxes in narrow labels.
            if overlap_ratio < 0.20 and center_distance > max(35.0, label_width * 0.65):
                continue

            score = gap + center_distance * 0.15 - overlap_ratio * 20
            candidates.append((score, candidate["text"]))

        if not candidates:
            return None
        return min(candidates, key=lambda item: item[0])[1]

    def find_label(pattern: str) -> dict[str, Any] | None:
        regex = re.compile(pattern, re.IGNORECASE)
        for block in blocks:
            if regex.search(block["text"]):
                return block
        return None

    def date_from(value: str | None) -> str | None:
        if not value:
            return None
        date_pattern = re.compile(
            r"\b(?:\d{1,2}\s+[A-Z]{3,9}\s+\d{4}|"
            r"\d{1,4}[./-]\d{1,2}[./-]\d{2,4}|\d{8})\b",
            re.IGNORECASE,
        )
        match = date_pattern.search(value)
        return _parse_visual_date(match.group(0)) if match else None

    # Passport/document number (including common OCR misspelling "Passort").
    label = find_label(
        r"(?:passport|passort|document)\s*(?:n\.?|no\.?|number|#)"
    )
    value = value_below(label) if label else None
    if value:
        match = re.search(r"\b[A-Z0-9-]{4,15}\b", value, re.IGNORECASE)
        if match:
            fields["doc_number"] = match.group(0).upper()

    label = find_label(r"nationality")
    value = value_below(label) if label else None
    if value:
        cleaned = re.sub(r"[^A-Z ]", "", value.upper()).strip()
        if cleaned:
            fields["nationality"] = cleaned

    label = find_label(r"(?:date\s+of\s+birth|birth\s+date)")
    value = value_below(label) if label else None
    parsed_date = date_from(value)
    if parsed_date:
        fields["date_of_birth"] = parsed_date

    label = find_label(
        r"(?:date\s+of\s+(?:expiry|expiration)|expiry\s+date|expiration\s+date)"
    )
    value = value_below(label) if label else None
    parsed_date = date_from(value)
    if parsed_date:
        fields["expiry_date"] = parsed_date

    label = find_label(r"(?:date\s+of\s+issue|issue\s+date)")
    value = value_below(label) if label else None
    parsed_date = date_from(value)
    if parsed_date:
        fields["issue_date"] = parsed_date

    label = find_label(r"(?:sex|gender)")
    value = value_below(label, max_gap=80.0) if label else None
    if value:
        match = re.search(r"\b(M|F|X)\b", value.upper())
        if match:
            fields["sex"] = match.group(1)

    return fields


# --------------------------------------------------
# MAIN OCR FUNCTION
# --------------------------------------------------

def extract_ocr(
    image_path: str,
    processed_out_path: str | None = None
) -> dict[str, Any]:

    flags: list[str] = []

    image = cv2.imread(str(image_path))

    if image is None:
        return {
            "doc_type": "unknown",
            "quality": 0.0,
            "mrz_data": {},
            "viz_data": {},
            "raw_blocks": [],
            "avg_ocr_confidence": 0.0,
            "flags": ["IMAGE_UNREADABLE"]
        }

    processed = _warp_document(image)

    if processed_out_path:
        try:
            Path(processed_out_path).parent.mkdir(
                parents=True, exist_ok=True
            )

            if not cv2.imwrite(str(processed_out_path), processed):
                flags.append("PROCESSED_IMAGE_WRITE_FAILED")

        except Exception:
            flags.append("PROCESSED_IMAGE_WRITE_FAILED")

    gray = cv2.cvtColor(processed, cv2.COLOR_BGR2GRAY)

    blur_score = float(
        cv2.Laplacian(gray, cv2.CV_64F).var()
    )

    resolution_score = min(
        1.0,
        (processed.shape[0] * processed.shape[1]) / 1_500_000
    )

    sharpness_score = min(1.0, blur_score / 300.0)

    quality = round(
        100.0 * (
            0.75 * sharpness_score +
            0.25 * resolution_score
        ),
        2
    )

    if blur_score < 80:
        flags.append("IMAGE_BLURRY")

    # PaddleOCR extraction.
    raw_blocks: list[dict[str, Any]] = []
    reader = _get_paddle_reader()

    if reader is None:
        flags.append("PADDLE_OCR_UNAVAILABLE")

    else:
        try:
            results = reader.predict(processed)

            for page in results:
                page_data = page.json.get("res", {})

                texts = page_data.get("rec_texts", [])
                scores = page_data.get("rec_scores", [])
                boxes = page_data.get("rec_polys", [])

                for index, recognized_text in enumerate(texts):
                    recognized_text = str(
                        recognized_text
                    ).strip()

                    if not recognized_text:
                        continue

                    confidence = (
                        float(scores[index])
                        if index < len(scores) else 0.0
                    )

                    box = (
                        boxes[index]
                        if index < len(boxes) else []
                    )

                    raw_blocks.append({
                        "text": recognized_text,
                        "confidence": confidence,
                        "bbox": [
                            [
                                float(point[0]),
                                float(point[1])
                            ]
                            for point in box
                        ] if box is not None else []
                    })

            print(
                f"[OCR] Successfully extracted "
                f"{len(raw_blocks)} text regions."
            )

        except Exception as exc:
            print(f"[OCR] Processing failed: {exc}")
            flags.append("PADDLE_OCR_FAILED")

    text = "\n".join(
        block["text"] for block in raw_blocks
    )

    # MRZ candidate detection.
    mrz_lines, detected_type = _parse_mrz_lines(text)

    if detected_type in ("TD3", "TD3_CANDIDATE"):
        mrz_data = _td3_fields(
            mrz_lines,
            allow_candidate=True
        )
    elif detected_type == "TD1":
        mrz_data = _td1_fields(mrz_lines)
    elif detected_type == "TD2":
        mrz_data = _td2_fields(mrz_lines)
    else:
        mrz_data = {"mrz_lines": mrz_lines}

    if detected_type == "TD3_CANDIDATE":
        flags.append("MRZ_CANDIDATE_NONSTANDARD_LENGTH")

    if not mrz_lines:
        flags.append("MRZ_NOT_DETECTED")

    # Optional FastMRZ results.
    fastmrz_data = _fastmrz_fields(str(image_path))

    for key, value in fastmrz_data.items():
        if value not in (None, ""):
            mrz_data.setdefault(key, value)

    # Visual field extraction.
    viz_data = _viz_fields_from_blocks(raw_blocks)

    confidences = [
        block["confidence"]
        for block in raw_blocks
        if block["confidence"] > 0
    ]

    average_confidence = (
        float(mean(confidences))
        if confidences else 0.0
    )

    doc_type = detected_type.upper()

    if doc_type == "UNKNOWN":
        doc_type = "UNKNOWN"

    return {
        "doc_type": doc_type,
        "quality": quality,
        "mrz_data": mrz_data,
        "viz_data": viz_data,
        "raw_blocks": raw_blocks,
        "avg_ocr_confidence": average_confidence,
        "flags": flags
    }
