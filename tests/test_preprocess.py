import unittest
from pathlib import Path

from app.preprocess import _is_plausible_receipt_crop, preprocess_receipt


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


if __name__ == "__main__":
    unittest.main()
