# Module 2 — Document Validation

This module validates Indian passport OCR/MRZ output using ICAO 9303 structure
and check-digit rules. Foreign passports, visas, and other document families
are marked out of scope.

## Implemented behavior

- TD1, TD2, and TD3 MRZ structure checks
- ICAO 9303 check-digit validation
- Document-number format checks
- Birth-date and expiry-date checks
- Date chronology checks
- ISO3 country-code validation
- Visual-zone and MRZ consistency checks
- Local SQLite watchlist lookup
- Optional authorized API watchlist lookup
- Document-number and name watchlist lookup when the configured source supports it

## Main file

- `validation.py`

## Usage

```python
from modules.validation.validation import validate_document

result = validate_document(ocr_output)
print(result["mrz_trusted"])
print(result["flags"])
```

## Configuration

Optional watchlist API environment variables:

```powershell
$env:WATCHLIST_API_URL = "https://your-authorized-service.example/watchlist"
$env:WATCHLIST_API_TOKEN = "your-token"
$env:WATCHLIST_API_TIMEOUT = "3"
```

If no API URL is configured, the module reads `db/screening.db`.

## Limitations

- Validation does not verify against an issuing authority or official registry.
- It does not read an electronic passport chip or perform PKI validation.
- Visual OCR fields are provisional when MRZ check digits fail.
