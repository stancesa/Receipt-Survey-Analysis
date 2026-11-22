import unittest
from unittest.mock import patch

import numpy as np

from app.receipt_intake import _ocr_data, assess_image_quality, build_ocr_variants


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
                   return_value={"text": ["tile"], "conf": ["90"]}) as ocr:
            data = _ocr_data(image, "--oem 1 --psm 6")
        self.assertIn("text", data)
        self.assertIn("conf", data)
        self.assertGreater(ocr.call_count, 1)

    def test_builds_a_dedicated_lower_receipt_variant(self):
        from pathlib import Path
        image_path = Path(__file__).parent / "sample images" / "Fortinos_October 18, 2025_closer.jpg"
        _, variants, _ = build_ocr_variants(str(image_path))
        self.assertIn("receipt_lower_section", variants)
        self.assertLess(variants["receipt_lower_section"].shape[0], variants["receipt_rectified"].shape[0])
