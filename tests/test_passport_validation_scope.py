import unittest

from modules.ocr.ocr_module import _td3_fields
from modules.validation.validation import _mrz_digit, validate_document


def _valid_td3_lines():
    first = "P<INDKUMAR<<AARAV".ljust(44, "<")
    document = "A12345671"
    birth = "910202"
    expiry = "320202"
    personal = "TEST5671".ljust(14, "<")
    second = document + str(_mrz_digit(document)) + "IND" + birth + str(_mrz_digit(birth))
    second += "M" + expiry + str(_mrz_digit(expiry)) + personal + str(_mrz_digit(personal))
    second += str(_mrz_digit(second[0:10] + second[13:20] + second[21:43]))
    return [first, second]


class PassportValidationScopeTests(unittest.TestCase):
    def test_non_passports_are_out_of_scope(self):
        for document_type in ("AADHAAR", "PAN", "DRIVING_LICENSE", "VOTER_ID", "FOREIGN_PASSPORT", "VISA"):
            with self.subTest(document_type=document_type):
                result = validate_document({"document_type": document_type, "fields": {}})
                self.assertFalse(result["valid"])
                self.assertIn("DOCUMENT_OUT_OF_SCOPE", result["flags"])

    def test_unknown_document_requests_manual_review(self):
        result = validate_document({"document_type": "UNKNOWN", "fields": {}})
        self.assertFalse(result["valid"])
        self.assertIn("DOCUMENT_TYPE_UNRECOGNIZED", result["flags"])

    def test_valid_indian_passport_td3_is_trusted(self):
        lines = _valid_td3_lines()
        result = validate_document({
            "document_type": "PASSPORT",
            "mrz_data": _td3_fields(lines),
            "viz_data": {
                "doc_number": "A12345671",
                "nationality": "INDIAN",
                "date_of_birth": "02/02/1991",
                "expiry_date": "02/02/2032",
            },
        }, db_path=":memory:")
        self.assertTrue(result["mrz_trusted"])
        self.assertTrue(result["valid"])

    def test_broken_mrz_check_digit_is_untrusted(self):
        lines = _valid_td3_lines()
        second = lines[1]
        lines[1] = second[:9] + ("0" if second[9] != "0" else "1") + second[10:]
        result = validate_document({
            "document_type": "PASSPORT",
            "mrz_data": _td3_fields(lines),
            "viz_data": {},
        }, db_path=":memory:")
        self.assertFalse(result["mrz_trusted"])
        self.assertIn("MRZ_CHECK_DIGIT_INVALID", result["flags"])

    def test_missing_issuer_cannot_pass_as_indian_passport(self):
        result = validate_document({
            "document_type": "PASSPORT",
            "mrz_data": {"mrz_type": "TD3", "mrz_lines": []},
            "viz_data": {},
        }, db_path=":memory:")
        self.assertFalse(result["valid"])
        self.assertFalse(result["checks"]["issuing_country_valid"])


if __name__ == "__main__":
    unittest.main()
