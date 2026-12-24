import tempfile
import unittest
import sys
from pathlib import Path
from unittest.mock import patch

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "modules" / "tampering"))
from analyzer import analyze_document, check_image_quality
from fusion import fuse_results


class MultiDocumentTamperingTests(unittest.TestCase):
    def _image(self, path: Path, image_format: str = "PNG") -> None:
        Image.new("RGB", (640, 480), color=(210, 220, 230)).save(path, format=image_format)

    def test_webp_quality_is_accepted(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "card.webp"
            self._image(path, "WEBP")
            result = check_image_quality(path)
        self.assertTrue(result["accepted"])
        self.assertEqual(result["format"], "WEBP")
        self.assertFalse(result["is_jpeg"])

    def test_non_passport_skips_stamp_signal(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "card.png"
            self._image(path)
            signal = {"score": 0.0, "flags": [], "heatmap": None}
            with (
                patch("analyzer.check_metadata", return_value=signal),
                patch("analyzer.check_ela", return_value=signal),
                patch("analyzer.check_trufor", return_value=signal),
                patch("analyzer.check_stamp") as stamp,
                patch("fusion._save_overlay", return_value=None),
            ):
                result = analyze_document(path, document_type="AADHAAR")

        stamp.assert_not_called()
        self.assertEqual(result["doc_type"], "AADHAAR")
        self.assertIsNone(result["signals"]["stamp"]["score"])

    def test_no_available_signals_is_not_reported_as_clean(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "card.png"
            self._image(path)
            quality = check_image_quality(path)
            signals = {
                "trufor": {"score": None, "flags": ["trufor_url_not_set"]},
                "ela": {"score": None, "flags": ["skipped_lossless_format"]},
                "metadata": {"score": None, "flags": []},
                "stamp": {"score": None, "flags": ["skipped_no_templates"]},
            }
            with patch("fusion._save_overlay", return_value=None):
                result = fuse_results(quality, signals, doc_type="AADHAAR")
        self.assertIsNone(result["tampering_score"])
        self.assertEqual(result["verdict"], "UNAVAILABLE")

    def test_metadata_without_other_forensics_cannot_clear_png(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "passport.png"
            self._image(path)
            quality = check_image_quality(path)
            signals = {
                "trufor": {"score": None, "flags": ["trufor_url_not_set"]},
                "ela": {"score": None, "flags": ["skipped_lossless_format"]},
                "metadata": {"score": 0.0, "flags": ["no_exif_metadata"]},
                "stamp": {"score": None, "flags": ["skipped_no_templates"]},
            }
            with patch("fusion._save_overlay", return_value=None):
                result = fuse_results(quality, signals, doc_type="PASSPORT")
        self.assertIsNone(result["tampering_score"])
        self.assertEqual(result["verdict"], "UNAVAILABLE")


if __name__ == "__main__":
    unittest.main()
