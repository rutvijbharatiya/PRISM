# PRISM — Indian passport screening

PRISM's hackathon scope is Indian passport screening. The desktop flow runs
passport image quality checks, OCR/MRZ extraction, ICAO check-digit and field
validation, tampering forensics, and an optional live face comparison.

## Run locally

Use Python 3.13 for PaddleOCR/PaddlePaddle compatibility:

```bash
python3.13 -m venv .venv-paddle
source .venv-paddle/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python main.py
```

Use this Python 3.13 environment to launch PRISM. PaddlePaddle is not
available for Python 3.14 in this setup, so an older `.venv` can open the UI
but cannot run passport OCR.

For the live camera window, install the GUI-enabled `opencv-python` package
from `requirements.txt`. If `opencv-python-headless` was installed earlier,
remove it first with `pip uninstall -y opencv-python-headless`.

## Test fixtures

- `datasets/indian_passports/positive/` has ten synthetic fixtures with
  structurally valid TD3 MRZ check digits.
- `datasets/indian_passports/dummy/` has ten synthetic fixtures with invalid
  MRZ check digits.

All fixtures are visibly marked as specimens. A positive validation result
checks format and fields; it does not prove that a passport is genuine or
issued by an authority. The optional duplicate face gallery is empty by
default. Add enrolled references under `db/registered_passports/` only when
you have permission to use them.

TruFor runs separately in Google Colab. Set `TRUFOR_URL` to its active tunnel
URL to enable that signal; other forensic signals still run locally.
