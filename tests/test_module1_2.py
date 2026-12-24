import json
import sqlite3
import tempfile
from contextlib import closing
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from unittest.mock import patch

from config import VALID_ISO3_CODES
from modules.validation import validation
from modules.ocr.ocr_module import _td1_fields, _td2_fields


def _check_digit(value: str) -> str:
    return str(validation._mrz_digit(value))


def _td1_lines() -> list[str]:
    first = "I<INDAB1234567" + _check_digit("AB1234567")
    first += "12345678901234"
    first += _check_digit("12345678901234")

    second = "060315" + _check_digit("060315")
    second += "M340109" + _check_digit("340109")
    second += "IND12345678901"
    second += _check_digit(first[5:30] + second[0:29])

    third = "SMITH<<JOHN".ljust(30, "<")
    return [first, second, third]


def _td2_lines() -> list[str]:
    first = "P<IND" + "SMITH<<JOHN".ljust(31, "<")
    second = "AB1234567" + _check_digit("AB1234567")
    second += "IND060315" + _check_digit("060315")
    second += "M340109" + _check_digit("340109")
    second += "1234567"
    second += _check_digit(second[0:10] + second[13:20] + second[21:35])
    return [first, second]


class ModuleOneTwoTests(unittest.TestCase):
    def test_td1_check_digits_and_fields(self) -> None:
        lines = _td1_lines()
        checks = validation._td1_checks(lines)
        fields = _td1_fields(lines)

        self.assertTrue(checks["valid"])
        self.assertEqual(fields["doc_number"], "AB1234567")
        self.assertEqual(fields["nationality"], "IND")
        self.assertEqual(fields["date_of_birth"], "060315")
        self.assertEqual(fields["expiry_date"], "340109")

    def test_td2_check_digits_and_fields(self) -> None:
        lines = _td2_lines()
        checks = validation._td2_checks(lines)
        fields = _td2_fields(lines)

        self.assertTrue(checks["valid"])
        self.assertEqual(fields["doc_number"], "AB1234567")
        self.assertEqual(fields["nationality"], "IND")
        self.assertEqual(fields["date_of_birth"], "060315")
        self.assertEqual(fields["expiry_date"], "340109")

    def test_invalid_check_digit_is_untrusted(self) -> None:
        lines = _td2_lines()
        broken = list(lines)
        broken[1] = broken[1][:9] + ("0" if broken[1][9] != "0" else "1") + broken[1][10:]

        result = validation.validate_document(
            {
                "mrz_data": {"mrz_lines": broken},
                "viz_data": {},
            },
            db_path=":memory:",
        )

        self.assertFalse(result["mrz_trusted"])
        self.assertIn("MRZ_CHECK_DIGIT_INVALID", result["flags"])

    def test_td1_and_td2_validate_as_trusted(self) -> None:
        for lines, fields in (
            (_td1_lines(), _td1_fields(_td1_lines())),
            (_td2_lines(), _td2_fields(_td2_lines())),
        ):
            with self.subTest(mrz_type=fields["mrz_type"]):
                result = validation.validate_document(
                    {
                        "mrz_data": fields,
                        "viz_data": {
                            "doc_number": fields["doc_number"],
                            "nationality": "IND",
                            "date_of_birth": "15/03/2006",
                            "expiry_date": "09/01/2034",
                        },
                    },
                    db_path=":memory:",
                )

                self.assertTrue(result["mrz_trusted"])
                self.assertTrue(result["icao_standard"])
                self.assertTrue(result["viz_mrz_match"])
                self.assertEqual(result["selected_doc_number"], "AB1234567")

    def test_azerbaijan_pc_passport_code_is_valid_td3(self) -> None:
        lines = [
            "PCAZEABDULLAYEV<<DIL<<<<<<<<<<<<<<<<<<<<<<<<",
            "C193895647AZE9408148M28081525188L2V<<<<<<<42",
        ]
        result = validation._td3_checks(lines)
        self.assertTrue(result["valid"])

    def test_visual_document_number_removes_mrz_check_digit(self) -> None:
        self.assertEqual(validation._document_number("TST1234567"), "TST123456")

    def test_unreadable_image_returns_ocr_failure(self) -> None:
        from modules.ocr.ocr_module import extract_ocr

        result = extract_ocr("missing-document-image.png")

        self.assertEqual(result["doc_type"], "unknown")
        self.assertIn("IMAGE_UNREADABLE", result["flags"])

    def test_iso3_set_contains_complete_country_codes(self) -> None:
        self.assertIn("IND", VALID_ISO3_CODES)
        self.assertIn("USA", VALID_ISO3_CODES)
        self.assertNotIn("TST", VALID_ISO3_CODES)

    def test_local_watchlist_lookup(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
            db_path = Path(directory) / "watchlist.db"
            with closing(sqlite3.connect(db_path)) as connection:
                with connection:
                    connection.execute(
                        "CREATE TABLE watchlist (doc_number TEXT, reason TEXT)"
                    )
                    connection.execute(
                        "INSERT INTO watchlist VALUES (?, ?)",
                        ("AB1234567", "Test watchlist entry"),
                    )

            hit, reason, available = validation._watchlist_lookup(
                str(db_path),
                "AB1234567",
            )

        self.assertTrue(hit)
        self.assertEqual(reason, "Test watchlist entry")
        self.assertTrue(available)

    def test_api_watchlist_lookup(self) -> None:
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                body = json.dumps({
                    "hit": True,
                    "reason": "API watchlist entry",
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_args: object) -> None:
                return

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        url = f"http://127.0.0.1:{server.server_port}/watchlist"
        try:
            with patch.object(validation, "WATCHLIST_API_URL", url):
                hit, reason, available = validation._watchlist_lookup(
                    ":memory:",
                    "AB1234567",
                )
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

        self.assertTrue(hit)
        self.assertEqual(reason, "API watchlist entry")
        self.assertTrue(available)


if __name__ == "__main__":
    unittest.main()
