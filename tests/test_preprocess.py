import unittest
from pathlib import Path

from app.preprocess import _is_plausible_receipt_crop, crop_to_receipt_border, lift_shadows, preprocess_receipt


class TestReceiptPreprocessing(unittest.TestCase):
    def test_rejects_extreme_crop_shapes(self):
        self.assertFalse(_is_plausible_receipt_crop((2124, 1600), (2075, 82)))
        self.assertFalse(_is_plausible_receipt_crop((2124, 1600), (23238, 1400)))
        self.assertTrue(_is_plausible_receipt_crop((2124, 1600), (2075, 500)))

    def test_supplied_receipt_does_not_produce_a_degenerate_crop(self):
        image_path = Path(__file__).parent / "sample images" / "Fortinos_October 18, 2025.jpg"
        result = preprocess_receipt(str(image_path))

        self.assertLessEqual(
            max(
                result["clean_for_ocr"].shape[0] / result["clean_for_ocr"].shape[1],
                result["clean_for_ocr"].shape[1] / result["clean_for_ocr"].shape[0],
            ),
            10,
        )
        self.assertGreaterEqual(
            result["warped"].shape[1],
            result["rotated"].shape[1] * 0.15,
        )

    def test_shadow_lift_increases_dark_tones_without_clipping(self):
        source = __import__("numpy").array([[20, 60, 128, 220]], dtype="uint8")
        lifted = lift_shadows(source)
        self.assertGreater(int(lifted[0, 0]), int(source[0, 0]))
        self.assertLess(int(lifted[0, 2]), 220)

    def test_brightness_fallback_crops_a_tall_receipt_on_dark_background(self):
        import numpy as np
        image = np.full((1000, 800), 25, dtype=np.uint8)
        image[100:900, 260:540] = 220
        cropped, quad = crop_to_receipt_border(image)
        self.assertIsNotNone(quad)
        self.assertGreater(cropped.shape[0], cropped.shape[1])


if __name__ == "__main__":
    unittest.main()
