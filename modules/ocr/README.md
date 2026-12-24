# Module 1 — OCR and MRZ Extraction

This module extracts machine-readable zone (MRZ) data and visual fields from Indian passports. Foreign passports, visas, and other identity documents are out of scope.

## Implemented behavior

- PaddleOCR text extraction
- Optional FastMRZ extraction
- Document perspective correction
- TD1, TD2, and TD3 MRZ detection
- TD1, TD2, and TD3 field extraction
- Visual-zone field extraction
- Indian passport classification using the issuing-country code and visual text
- Stable normalized `fields` output for passport identity fields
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

The module retains the legacy keys (`doc_type`, `quality`, `mrz_data`, `viz_data`,
`raw_blocks`, `avg_ocr_confidence`, and `flags`) and adds:

- `document_type`: `PASSPORT`, `FOREIGN_PASSPORT`, `VISA`, or `UNKNOWN`
- `has_mrz` and `mrz_lines`
- `fields`: normalized passport fields
- `display_fields`: UI-safe display values
- `raw_text`: all recognized OCR text lines

## Limitations

- OCR accuracy depends on image quality and document layout.
- PaddleOCR requires a compatible PaddlePaddle runtime; without it, the module returns a clear availability flag and still returns the normalized empty contract.
- A failed or partial OCR result is reported through flags.
- This module extracts data but does not determine document authenticity.
