import json
import re
import sqlite3
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from config import (
    DB_PATH,
    VALID_ISO3_CODES,
    WATCHLIST_API_TIMEOUT,
    WATCHLIST_API_TOKEN,
    WATCHLIST_API_URL,
)


def _normalized(value: Any) -> str:
    """Normalize a field for comparison."""
    return re.sub(r"[^A-Z0-9]", "", str(value or "").upper())


def _document_number(value: Any) -> str:
    normalized = _normalized(value)
    if len(normalized) == 10 and normalized[-1].isdigit():
        return normalized[:9]
    return normalized


def _date_value(value: Any, is_mrz: bool = False) -> date | None:
    """Convert supported visual or MRZ date formats to a date object."""
    text = str(value or "").strip()
    if not text:
        return None

    if is_mrz and re.fullmatch(r"\d{6}", text):
        year = int(text[:2])
        current_year = date.today().year % 100
        cutoff = (current_year + 10) % 100
        full_year = 2000 + year if year <= cutoff else 1900 + year

        try:
            return date(full_year, int(text[2:4]), int(text[4:6]))
        except ValueError:
            return None

    digits = re.sub(r"\D", "", text)
    if len(digits) == 8:
        for fmt in ("%Y%m%d", "%d%m%Y", "%m%d%Y"):
            try:
                return datetime.strptime(digits, fmt).date()
            except ValueError:
                continue

    if len(digits) == 6:
        try:
            return datetime.strptime(digits, "%d%m%y").date()
        except ValueError:
            return None

    return None


def _mrz_digit(value: str) -> int:
    """Calculate an ICAO 9303 MRZ check digit."""
    weights = (7, 3, 1)
    total = 0

    for index, character in enumerate(value):
        if character.isdigit():
            number = int(character)
        elif "A" <= character <= "Z":
            number = ord(character) - ord("A") + 10
        elif character == "<":
            number = 0
        else:
            # Invalid MRZ characters should not silently become zero.
            raise ValueError(f"Invalid MRZ character: {character!r}")

        total += number * weights[index % 3]

    return total % 10


def _td3_checks(lines: Any) -> dict[str, bool]:
    """Validate TD3 structure-dependent check digits."""
    failed = {
        "document_number": False,
        "date_of_birth": False,
        "expiry_date": False,
        "personal_number": False,
        "composite": False,
        "valid": False,
    }

    if not isinstance(lines, list) or len(lines) != 2:
        return failed

    first, second = (str(line).upper() for line in lines)

    if (
        len(first) != 44
        or len(second) != 44
        or not first.startswith("P<")
        or not re.fullmatch(r"[A-Z0-9<]{44}", first)
        or not re.fullmatch(r"[A-Z0-9<]{44}", second)
    ):
        return failed

    try:
        checks = {
            "document_number": (
                second[9].isdigit()
                and _mrz_digit(second[0:9]) == int(second[9])
            ),
            "date_of_birth": (
                second[19].isdigit()
                and _mrz_digit(second[13:19]) == int(second[19])
            ),
            "expiry_date": (
                second[27].isdigit()
                and _mrz_digit(second[21:27]) == int(second[27])
            ),
            "personal_number": (
                second[42].isdigit()
                and _mrz_digit(second[28:42]) == int(second[42])
            ),
            "composite": (
                second[43].isdigit()
                and _mrz_digit(
                    second[0:10] + second[13:20] + second[21:43]
                ) == int(second[43])
            ),
        }
    except (ValueError, IndexError):
        return failed

    checks["valid"] = all(checks.values())
    return checks


def _td1_checks(lines: Any) -> dict[str, bool | None]:
    failed: dict[str, bool | None] = {
        "document_number": False,
        "date_of_birth": False,
        "expiry_date": False,
        "personal_number": False,
        "composite": False,
        "valid": False,
    }
    if not isinstance(lines, list) or len(lines) != 3:
        return failed

    first, second, third = (str(line).upper() for line in lines)
    if (
        len(first) != 30
        or len(second) != 30
        or len(third) != 30
        or not re.fullmatch(r"[A-Z0-9<]{30}", first)
        or not re.fullmatch(r"[A-Z0-9<]{30}", second)
        or not re.fullmatch(r"[A-Z0-9<]{30}", third)
    ):
        return failed

    try:
        checks: dict[str, bool | None] = {
            "document_number": (
                first[14].isdigit()
                and _mrz_digit(first[5:14]) == int(first[14])
            ),
            "date_of_birth": (
                second[6].isdigit()
                and _mrz_digit(second[0:6]) == int(second[6])
            ),
            "expiry_date": (
                second[14].isdigit()
                and _mrz_digit(second[8:14]) == int(second[14])
            ),
            "personal_number": (
                first[29].isdigit()
                and _mrz_digit(first[15:29]) == int(first[29])
            ),
            "composite": (
                second[29].isdigit()
                and _mrz_digit(
                    first[5:30] + second[0:29]
                ) == int(second[29])
            ),
        }
    except (ValueError, IndexError):
        return failed

    checks["valid"] = all(
        value is True for key, value in checks.items()
        if key != "valid"
    )
    return checks


def _td2_checks(lines: Any) -> dict[str, bool | None]:
    failed: dict[str, bool | None] = {
        "document_number": False,
        "date_of_birth": False,
        "expiry_date": False,
        "personal_number": None,
        "composite": False,
        "valid": False,
    }
    if not isinstance(lines, list) or len(lines) != 2:
        return failed

    first, second = (str(line).upper() for line in lines)
    if (
        len(first) != 36
        or len(second) != 36
        or not re.fullmatch(r"[A-Z0-9<]{36}", first)
        or not re.fullmatch(r"[A-Z0-9<]{36}", second)
    ):
        return failed

    try:
        checks: dict[str, bool | None] = {
            "document_number": (
                second[9].isdigit()
                and _mrz_digit(second[0:9]) == int(second[9])
            ),
            "date_of_birth": (
                second[19].isdigit()
                and _mrz_digit(second[13:19]) == int(second[19])
            ),
            "expiry_date": (
                second[27].isdigit()
                and _mrz_digit(second[21:27]) == int(second[27])
            ),
            "personal_number": None,
            "composite": (
                second[35].isdigit()
                and _mrz_digit(
                    second[0:10] + second[13:20] + second[21:35]
                ) == int(second[35])
            ),
        }
    except (ValueError, IndexError):
        return failed

    checks["valid"] = all(
        value is True for key, value in checks.items()
        if key != "personal_number"
    )
    return checks


def _mrz_type(lines: Any) -> str:
    if not isinstance(lines, list):
        return "UNKNOWN"
    if len(lines) == 2 and all(len(str(line)) == 44 for line in lines):
        return "TD3"
    if len(lines) == 2 and all(len(str(line)) == 36 for line in lines):
        return "TD2"
    if len(lines) == 3 and all(len(str(line)) == 30 for line in lines):
        return "TD1"
    return "UNKNOWN"


def _checks_for_mrz(lines: Any) -> tuple[str, dict[str, bool | None]]:
    mrz_type = _mrz_type(lines)
    if mrz_type == "TD3":
        return mrz_type, _td3_checks(lines)
    if mrz_type == "TD2":
        return mrz_type, _td2_checks(lines)
    if mrz_type == "TD1":
        return mrz_type, _td1_checks(lines)
    return "UNKNOWN", {
        "document_number": False,
        "date_of_birth": False,
        "expiry_date": False,
        "personal_number": False,
        "composite": False,
        "valid": False,
    }


def _watchlist_lookup(
    db_path: str,
    doc_number: str,
) -> tuple[bool, str | None, bool]:
    """Read-only watchlist lookup."""
    if not doc_number:
        return False, None, False

    if WATCHLIST_API_URL:
        query = urlencode({"doc_number": doc_number})
        separator = "&" if "?" in WATCHLIST_API_URL else "?"
        request = Request(
            f"{WATCHLIST_API_URL}{separator}{query}",
            headers={
                "Accept": "application/json",
                **(
                    {"Authorization": f"Bearer {WATCHLIST_API_TOKEN}"}
                    if WATCHLIST_API_TOKEN else {}
                ),
            },
        )
        try:
            with urlopen(
                request,
                timeout=WATCHLIST_API_TIMEOUT,
            ) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            if exc.code == 404:
                return False, None, True
            return False, None, False
        except (OSError, URLError, UnicodeDecodeError, json.JSONDecodeError):
            return False, None, False

        if isinstance(payload, dict):
            hit = bool(
                payload.get("hit")
                or payload.get("matched")
                or payload.get("watchlist_hit")
            )
            reason = payload.get("reason") or payload.get("details")
            return hit, str(reason) if reason else None, True
        if isinstance(payload, list):
            return bool(payload), str(payload[0]) if payload else None, True
        return False, None, False

    if not Path(db_path).is_file():
        return False, None, False

    try:
        database_uri = (
            f"file:{Path(db_path).resolve().as_posix()}?mode=ro"
        )
        with sqlite3.connect(
            database_uri,
            uri=True,
            timeout=1.0,
        ) as connection:
            row = connection.execute(
                """
                SELECT reason
                FROM watchlist
                WHERE UPPER(doc_number) = UPPER(?)
                LIMIT 1
                """,
                (doc_number,),
            ).fetchone()

        return (True, str(row[0]), True) if row else (False, None, True)

    except (sqlite3.Error, OSError, ValueError):
        return False, None, False


def validate_document(
    ocr_output: dict,
    db_path: str = DB_PATH,
) -> dict:
    """
    Validate OCR output without trusting malformed or checksum-failing MRZ data.

    MRZ-derived fields are trusted only when:
      1. There are exactly two TD3 lines.
      2. Both lines contain exactly 44 permitted characters.
      3. The first line starts with P<.
      4. All implemented TD3 check digits pass.

    If MRZ is not trusted, visual fields are used provisionally for document
    number and date checks. Visual OCR is not proof of authenticity.
    """
    flags: list[str] = []

    mrz_data = ocr_output.get("mrz_data") or {}
    viz_data = ocr_output.get("viz_data") or {}
    lines = mrz_data.get("mrz_lines", [])

    mrz_type, mrz_check_digits = _checks_for_mrz(lines)
    line_values = [str(line).upper() for line in lines] if isinstance(lines, list) else []
    icao_standard = bool(
        mrz_type == "TD3"
        and len(line_values) == 2
        and all(
            re.fullmatch(r"[A-Z0-9<]{44}", line)
            for line in line_values
        )
        and line_values[0].startswith("P<")
    ) or bool(
        mrz_type == "TD2"
        and len(line_values) == 2
        and all(
            re.fullmatch(r"[A-Z0-9<]{36}", line)
            for line in line_values
        )
        and line_values[0][:2] in {"P<", "I<", "A<", "C<", "V<"}
    ) or bool(
        mrz_type == "TD1"
        and len(line_values) == 3
        and all(
            re.fullmatch(r"[A-Z0-9<]{30}", line)
            for line in line_values
        )
        and line_values[0][:2] in {"I<", "A<", "C<", "V<"}
    )

    if not icao_standard:
        flags.append("MRZ_NOT_ICAO_TD3")

    # Then validate check digits. A structurally invalid MRZ cannot pass.
    mrz_trusted = bool(icao_standard and mrz_check_digits["valid"])

    if not mrz_check_digits["valid"]:
        flags.append("MRZ_CHECK_DIGIT_INVALID")

    if not mrz_trusted:
        flags.append("MRZ_UNTRUSTED_FIELDS_IGNORED")

    # Select the source for each field. Never prefer malformed MRZ values.
    if mrz_trusted:
        doc_number = _document_number(
            mrz_data.get("doc_number") or viz_data.get("doc_number") or ""
        )
        selected_birth = mrz_data.get("date_of_birth")
        selected_expiry = mrz_data.get("expiry_date")
        selected_nationality = str(
            mrz_data.get("nationality") or ""
        ).strip().upper()
        field_sources = {
            "doc_number": "mrz" if mrz_data.get("doc_number") else "visual",
            "date_of_birth": "mrz" if selected_birth else "visual",
            "expiry_date": "mrz" if selected_expiry else "visual",
            "nationality": "mrz" if selected_nationality else "visual",
        }
    else:
        doc_number = _document_number(viz_data.get("doc_number") or "")
        selected_birth = viz_data.get("date_of_birth")
        selected_expiry = viz_data.get("expiry_date")
        selected_nationality = str(
            viz_data.get("nationality") or ""
        ).strip().upper()
        field_sources = {
            "doc_number": "visual" if doc_number else "unavailable",
            "date_of_birth": "visual" if selected_birth else "unavailable",
            "expiry_date": "visual" if selected_expiry else "unavailable",
            "nationality": "visual" if selected_nationality else "unavailable",
        }

    # ISO3 validation: only a trusted MRZ country code is eligible.
    # A visual nationality such as "TESTLANDIAN" is not an ISO alpha-3 code.
    if mrz_trusted:
        iso_value = str(
            mrz_data.get("nationality")
            or mrz_data.get("issuing_country")
            or ""
        ).strip().upper()
    else:
        iso_value = ""

    iso_code_valid = iso_value in VALID_ISO3_CODES
    if not iso_code_valid:
        flags.append("ISO3_CODE_INVALID_OR_MISSING")

    # ICAO TD3 document-number field is at most 9 characters.
    doc_number_format_valid = bool(
        re.fullmatch(r"[A-Z0-9<]{1,9}", doc_number.upper())
    )
    if not doc_number_format_valid:
        flags.append("DOCUMENT_NUMBER_FORMAT_INVALID")

    # Compare VIZ and MRZ only when MRZ data has passed all trust checks.
    comparable = 0
    mismatches = 0

    if mrz_trusted:
        for field in (
            "doc_number",
            "nationality",
            "date_of_birth",
            "expiry_date",
        ):
            viz_value = viz_data.get(field)
            mrz_value = mrz_data.get(field)

            if not viz_value or not mrz_value:
                continue

            comparable += 1

            if field in ("date_of_birth", "expiry_date"):
                viz_date = _date_value(viz_value)
                mrz_date = _date_value(mrz_value, is_mrz=True)

                if (
                    viz_date is None
                    or mrz_date is None
                    or viz_date != mrz_date
                ):
                    mismatches += 1

            elif _normalized(viz_value) != _normalized(mrz_value):
                mismatches += 1

    viz_mrz_match = bool(
        mrz_trusted and comparable > 0 and mismatches == 0
    )

    if not mrz_trusted or comparable == 0:
        flags.append("VIZ_MRZ_COMPARISON_UNAVAILABLE")
    elif mismatches:
        flags.append("VIZ_MRZ_MISMATCH")

    # Date checks use trusted MRZ dates, or visual dates provisionally.
    expiry = _date_value(
        selected_expiry,
        is_mrz=bool(mrz_trusted and field_sources["expiry_date"] == "mrz"),
    )
    today = date.today()

    expired = expiry is not None and expiry < today
    expiring_soon = (
        expiry is not None
        and not expired
        and expiry <= today + timedelta(days=180)
    )

    if expiry is None:
        flags.append("EXPIRY_DATE_INVALID_OR_MISSING")
    elif expired:
        flags.append("DOCUMENT_EXPIRED")
    elif expiring_soon:
        flags.append("DOCUMENT_EXPIRING_SOON")

    birth = _date_value(
        selected_birth,
        is_mrz=bool(
            mrz_trusted and field_sources["date_of_birth"] == "mrz"
        ),
    )

    if birth is None:
        flags.append("DATE_OF_BIRTH_INVALID_OR_MISSING")
    elif birth > today:
        flags.append("DATE_OF_BIRTH_IN_FUTURE")

    if birth is not None and expiry is not None and expiry <= birth:
        flags.append("DATE_CHRONOLOGY_INVALID")

    # Watchlist lookup uses the selected document number:
    # trusted MRZ number if MRZ is valid, otherwise visual OCR number.
    watchlist_hit, watchlist_reason, watchlist_available = _watchlist_lookup(
        db_path,
        doc_number,
    )

    if watchlist_hit:
        flags.append("WATCHLIST_HIT")
    if not watchlist_available:
        flags.append("WATCHLIST_UNAVAILABLE")

    return {
        "icao_standard": bool(icao_standard),
        "mrz_type": mrz_type,
        "mrz_trusted": bool(mrz_trusted),
        "mrz_check_digits": mrz_check_digits,
        "viz_mrz_match": bool(viz_mrz_match),
        "comparable_fields": comparable,
        "mismatched_fields": mismatches,
        "field_sources": field_sources,
        "selected_doc_number": doc_number,
        "selected_nationality": selected_nationality,
        "selected_date_of_birth": (
            birth.isoformat() if birth else None
        ),
        "selected_expiry_date": (
            expiry.isoformat() if expiry else None
        ),
        "iso_code_valid": bool(iso_code_valid),
        "doc_number_format_valid": bool(doc_number_format_valid),
        "expired": bool(expired),
        "expiring_soon": bool(expiring_soon),
        "watchlist_hit": bool(watchlist_hit),
        "watchlist_available": bool(watchlist_available),
        "watchlist_reason": watchlist_reason,
        "flags": flags,
    }
