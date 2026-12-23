# Module 1 — OCR and MRZ Extraction

This module extracts machine-readable zone (MRZ) data and visual fields from passport and identity-document images.

## Implemented behavior

- PaddleOCR text extraction
- Optional FastMRZ extraction
- Document perspective correction
- TD1, TD2, and TD3 MRZ detection
- TD1, TD2, and TD3 field extraction
- Visual-zone field extraction
- OCR confidence and image-quality reporting

## Main file

- `ocr_module.py`

## Usage

```python
from modules.ocr.ocr_module import extract_ocr

result = extract_ocr("document.jpg")
print(result["mrz_data"])
print(result["viz_data"])
```

The module returns an OCR output dictionary containing `doc_type`, `quality`, `mrz_data`, `viz_data`, `raw_blocks`, `avg_ocr_confidence`, and `flags`.

## Limitations

- OCR accuracy depends on image quality and document layout.
- A failed or partial OCR result is reported through flags.
- This module extracts data but does not determine document authenticity.
