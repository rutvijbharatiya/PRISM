import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from modules.face_verification import verify_face


class DocumentFaceVerificationTests(unittest.TestCase):
    def test_small_detected_face_is_cropped_and_upscaled(self):
        with tempfile.TemporaryDirectory() as directory:
            image_path = Path(directory) / "card.png"
            crop_path = Path(directory) / "face.jpg"
            Image.new("RGB", (300, 200), color=(180, 170, 160)).save(image_path)
            with patch.object(
                verify_face.DeepFace,
                "extract_faces",
                return_value=[{"facial_area": {"x": 30, "y": 40, "w": 32, "h": 38}}],
            ):
                cropped, backend = verify_face._crop_detected_face(
                    str(image_path), crop_path, ("opencv",)
                )
            self.assertEqual(backend, "opencv")
            self.assertTrue(Path(cropped).is_file())
            crop = np.asarray(Image.open(cropped))
            self.assertGreaterEqual(min(crop.shape[:2]), 112)

    def test_face_match_does_not_index_upload_without_enrolled_gallery(self):
        with tempfile.TemporaryDirectory() as directory:
            doc = str(Path(directory) / "document.png")
            selfie = str(Path(directory) / "selfie.png")
            with (
                patch.object(verify_face, "CACHE_FILE", Path(directory) / "embeddings.pkl"),
                patch.object(verify_face, "_crop_detected_face", side_effect=[("doc_crop.jpg", "opencv"), ("live_crop.jpg", "opencv")]),
                patch.object(verify_face.DeepFace, "extract_faces", return_value=[{"is_real": True}]),
                patch.object(verify_face.DeepFace, "verify", return_value={"verified": True, "distance": 0.2}),
                patch.object(verify_face.DeepFace, "represent", return_value=[{"embedding": [1.0, 0.0]}]),
                patch.object(verify_face, "load_or_build_db", return_value=[]),
            ):
                result = verify_face.verify_live_against_document(doc, selfie)

        self.assertTrue(result["is_match"])
        self.assertTrue(result["is_live"])
        self.assertFalse(result["duplicate_id_hit"])
        self.assertFalse(result["indexed_document"])

    def test_prism_threshold_controls_face_decision(self):
        with tempfile.TemporaryDirectory() as directory:
            doc = str(Path(directory) / "document.png")
            selfie = str(Path(directory) / "selfie.png")
            with (
                patch.object(verify_face, "CACHE_FILE", Path(directory) / "embeddings.pkl"),
                patch.object(verify_face, "_crop_detected_face", side_effect=[("doc_crop.jpg", "opencv"), ("live_crop.jpg", "opencv")]),
                patch.object(verify_face.DeepFace, "extract_faces", return_value=[{"is_real": True}]),
                patch.object(verify_face.DeepFace, "verify", return_value={"verified": False, "distance": 0.40}),
                patch.object(verify_face.DeepFace, "represent", return_value=[{"embedding": [1.0, 0.0]}]),
                patch.object(verify_face, "load_or_build_db", return_value=[]),
            ):
                result = verify_face.verify_live_against_document(doc, selfie, threshold=0.50)

        self.assertTrue(result["is_match"])


if __name__ == "__main__":
    unittest.main()
