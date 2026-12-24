import unittest
from unittest.mock import patch

from modules.ocr.ocr_module import _classify_document, _fastmrz_fields, _merge_mrz_data


class IndianPassportOCRTests(unittest.TestCase):
    def test_classifies_indian_and_foreign_passports(self):
        self.assertEqual(_classify_document([], [], {"mrz_type": "TD3", "issuer_code": "IND"}), "PASSPORT")
        self.assertEqual(_classify_document([], [], {"mrz_type": "TD3", "issuer_code": "AZE"}), "FOREIGN_PASSPORT")
        self.assertEqual(_classify_document(["PASSPORT", "REPUBLIC OF INDIA"], []), "PASSPORT")
        self.assertEqual(_classify_document(["PASSPORT", "REPUBLIC OF AZERBAIJAN"], []), "FOREIGN_PASSPORT")

    def test_other_documents_are_out_of_scope(self):
        for text in (
            ["Government of India", "Aadhaar"],
            ["INCOME TAX DEPARTMENT", "Permanent Account Number"],
            ["Transport Department", "Driving Licence"],
            ["Election Commission of India", "EPIC"],
        ):
            with self.subTest(text=text):
                self.assertEqual(_classify_document(text, []), "UNKNOWN")

    def test_fastmrz_v3_fields_map_to_prism_contract(self):
        class Reader:
            def get_details(self, _path):
                return {
                    "status": "SUCCESS",
                    "mrz_type": "TD3",
                    "document_code": "P",
                    "issuer_code": "IND",
                    "document_number": "A12345671",
                    "surname": "KUMAR",
                    "given_name": "AARAV",
                    "nationality_code": "IND",
                    "birth_date": "1991-02-02",
                    "sex": "M",
                    "expiry_date": "2032-02-02",
                    "mrz_text": "P<INDKUMAR<<AARAV" + "<" * 27 + "\n" + "A123456717IND9102022M3202023TEST5671<<<<<<96",
                }

        with patch("modules.ocr.ocr_module._get_fastmrz_reader", return_value=Reader()):
            result = _fastmrz_fields("passport.jpg")

        self.assertEqual(result["doc_number"], "A12345671")
        self.assertEqual(result["nationality"], "IND")
        self.assertEqual(result["full_name"], "AARAV KUMAR")
        self.assertEqual(_classify_document([], [], result), "PASSPORT")

    def test_successful_fastmrz_replaces_noisy_ocr_candidate(self):
        parsed = _merge_mrz_data(
            {"mrz_type": "TD3_CANDIDATE", "mrz_lines": ["PCAZE" + "<" * 38]},
            {"status": "SUCCESS", "mrz_type": "TD3", "mrz_lines": ["PC" + "A" * 42]},
        )
        self.assertEqual(parsed["mrz_type"], "TD3")
        self.assertEqual(parsed["mrz_lines"][0], "PC" + "A" * 42)


if __name__ == "__main__":
    unittest.main()
