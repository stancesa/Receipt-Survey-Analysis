import unittest
from unittest.mock import patch

import numpy as np

from app.receipt_intake import (
    OcrCandidate, _ocr_candidate, _ocr_data, assess_image_quality, build_ocr_variants,
    run_receipt_intake,
)


class TestReceiptIntake(unittest.TestCase):
    def test_quality_flags_low_contrast_blurry_image(self):
        image = np.full((300, 300), 120, dtype=np.uint8)
        quality = assess_image_quality(image)
        self.assertIn("low_resolution", quality.issues)
        self.assertIn("blurred", quality.issues)
        self.assertIn("low_contrast", quality.issues)

    def test_quality_detects_heavy_shadows(self):
        image = np.zeros((1000, 1000), dtype=np.uint8)
        image[:, 500:] = 180
        quality = assess_image_quality(image)
        self.assertIn("heavy_shadows", quality.issues)

    def test_long_images_are_split_into_overlapping_tiles(self):
        image = np.full((5200, 1800), 255, dtype=np.uint8)
        with patch("app.receipt_intake.pytesseract.image_to_data",
                   return_value={"text": ["tile"], "conf": ["90"], "block_num": [1],
                                 "par_num": [1], "line_num": [1]}) as ocr:
            data = _ocr_data(image, "--oem 1 --psm 6")
        self.assertIn("text", data)
        self.assertIn("conf", data)
        self.assertGreater(ocr.call_count, 1)

    def test_candidate_retains_receipt_lines(self):
        data = {"text": ["MILK", "4.50", "TOTAL", "4.50"], "conf": ["90"] * 4,
                "page_num": [1] * 4, "block_num": [1] * 4,
                "par_num": [1] * 4, "line_num": [1, 1, 2, 2]}
        with patch("app.receipt_intake._ocr_data", return_value=data):
            candidate = _ocr_candidate("original", np.zeros((10, 10), dtype=np.uint8), 4)
        self.assertEqual(candidate.text, "MILK 4.50\nTOTAL 4.50")

    def test_full_receipt_is_selected_over_cropped_footer(self):
        quality = assess_image_quality(np.zeros((600, 600), dtype=np.uint8))
        candidates = [
            OcrCandidate("original_upscaled", 4, "MILK 4.50", 70, 8, 100),
            OcrCandidate("receipt_lower_section", 4, "offer", 90, 8, 120),
        ]
        with patch("app.receipt_intake.build_ocr_variants", return_value=(quality, {}, {})), \
             patch("app.receipt_intake._run_ocr_ensemble", return_value=candidates):
            text, diagnostics = run_receipt_intake("unused")
        self.assertEqual(text, "MILK 4.50")
        self.assertEqual(diagnostics["selected"]["variant"], "original_upscaled")

    def test_intake_redacts_card_numbers_split_across_lines(self):
        quality = assess_image_quality(np.zeros((600, 600), dtype=np.uint8))
        candidate = OcrCandidate("original_upscaled", 4, "CARD 4111 1111\n1111 1111", 80, 8, 100)
        with patch("app.receipt_intake.build_ocr_variants", return_value=(quality, {}, {})), \
             patch("app.receipt_intake._run_ocr_ensemble", return_value=[candidate]):
            text, _ = run_receipt_intake("unused")
        self.assertNotIn("4111", text)
        self.assertIn("[REDACTED_CREDIT_CARD]", text)

    def test_builds_a_dedicated_lower_receipt_variant(self):
        from pathlib import Path
        image_path = Path(__file__).parent / "sample images" / "Fortinos_October 18, 2025_closer.jpg"
        _, variants, _ = build_ocr_variants(str(image_path))
        self.assertIn("receipt_lower_section", variants)
        self.assertLess(variants["receipt_lower_section"].shape[0], variants["receipt_rectified"].shape[0])
