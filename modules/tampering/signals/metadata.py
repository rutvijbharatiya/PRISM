import json, re, sys, exifread
from datetime import datetime
from pathlib import Path
from PIL import Image

EDITOR_KEYWORDS = (
    "photoshop",
    "gimp",
    "canva",
    "picsart",
    "photopea",
    "lightroom",
    "affinity",
    "snapseed",
    "paint.net",
    "imagemagick",
    "photocraft",
    "coreldraw",
    "pixlr",
    "illustrator",
)
XMP_TOOL_RE = re.compile(r"<(?:xmp:CreatorTool|stEvt:softwareAgent)>(.*?)</", re.I | re.S)


def _parse_date(value: str):
    try:
        return datetime.strptime(value.strip(), "%Y:%m:%d %H:%M:%S")
    except ValueError:
        return None


def _find_editor(text: str):
    lower = text.lower()
    for kw in EDITOR_KEYWORDS:
        if kw in lower:
            return kw
    return None


def check_metadata(file_path: str | Path, is_jpeg: bool = True):
    flags = []
    candidates = []
    has_exif = False
    score = 0.0

    if is_jpeg:
        with open(file_path, "rb") as f:
            exif = exifread.process_file(f, details=False)
        has_exif = bool(exif)
        if exif.get("Image Software"):
            candidates.append(str(exif["Image Software"]).strip())
        original_dt = _parse_date(str(exif.get("EXIF DateTimeOriginal", "")))
        modified_dt = _parse_date(str(exif.get("Image DateTime", "")))
        if original_dt and modified_dt and modified_dt > original_dt:
            flags.append(f"timestamp_mismatch ({original_dt} < {modified_dt})")
            score = 0.5

    if not has_exif:
        flags.append("no_exif_metadata")

    with Image.open(file_path) as img:
        for k, v in img.info.items():
            if not isinstance(v, (bytes, str)):
                continue
            key = k.lower()
            text = v.decode("utf-8", "ignore") if isinstance(v, bytes) else v
            if key == "xmp" or "xmpmeta" in text:
                candidates += [m.strip() for m in XMP_TOOL_RE.findall(text) if m.strip()]
            elif key in {"software", "creatortool", "creator"} and text.strip():
                candidates.append(text.strip())

    for candidate in candidates:
        hit = _find_editor(candidate)
        if hit:
            flags.append(f"editing_software_detected ({hit})")
            score = 1.0
            break

    return {
        "score": score,
        "has_exif": has_exif,
        "software": candidates[0] if candidates else None,
        "flags": flags,
    }


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python3 modules/tampering/signals/metadata.py <image_path>", file=sys.stderr)
        sys.exit(2)
    is_jpg = Path(sys.argv[1]).suffix.lower() in {".jpg", ".jpeg", ".jpe", ".jfif"}
    print(json.dumps(check_metadata(sys.argv[1], is_jpeg=is_jpg), indent=2))
