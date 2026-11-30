import unittest
from pathlib import Path
from unittest.mock import patch

from app.receipt_evaluation import field_counts, item_counts, quad_iou, text_errors
from app.receipt_schema import Item, Receipt, ReceiptResponse, ValidationCheck
from benchmark_receipts import benchmark


class TestReceiptEvaluation(unittest.TestCase):
    def test_text_error_counts_after_normalization(self):
        self.assertEqual(text_errors("ONE  TWO", "one too"), (1, 7, 1, 2))
        self.assertEqual(text_errors("4111 1111 1111 1111", "4111 1111 1111 1111")[0], 0)

    def test_fields_and_duplicate_items(self):
        self.assertEqual(field_counts("total", "3.00", "3.0"), (1, 0, 0, True))
        self.assertEqual(field_counts("total", "3.00", None), (0, 0, 1, False))
        truth = [{"description": "Bread", "amount": "3.00"}] * 2
        self.assertEqual(item_counts(truth, truth[:1]), (1, 0, 1))

    def test_quad_iou(self):
        first = [{"x": 0, "y": 0}, {"x": 2, "y": 0}, {"x": 2, "y": 2}, {"x": 0, "y": 2}]
        second = [{"x": 1, "y": 0}, {"x": 3, "y": 0}, {"x": 3, "y": 2}, {"x": 1, "y": 2}]
        self.assertAlmostEqual(quad_iou(first, second), 1 / 3)

    def test_benchmark_aggregates_labeled_predictions(self):
        quad = [{"x": 0, "y": 0}, {"x": 2, "y": 0}, {"x": 2, "y": 2}, {"x": 0, "y": 2}]
        receipt = Receipt(
            ocr_text="TOTAL 12.34", total="12.34", needs_review=False,
            items=[Item(description="Tea", amount="12.34")],
            source_locations={"total": [quad]},
            validation=[ValidationCheck(name="total_reconciliation", status="pass")],
        )
        response = ReceiptResponse(request_id="example", file_name="example.png", request_received_on=0,
                                   success=True, image_width=20, image_height=20,
                                   pipeline_version="test", receipts=[receipt])
        label = {"ocr_text": "Total 12.34", "fields": {"total": "12.34"},
                 "items": [{"description": "tea", "amount": "12.34"}],
                 "needs_review": False, "source_locations": {"total": [quad]}}
        with patch("benchmark_receipts.analyze_image", return_value=response):
            stats = benchmark([(Path("example.png"), label)], [], enhance=False)
        self.assertEqual(stats["cer_errors"], 0)
        self.assertEqual(stats["fields"]["total"], [1, 0, 0, 1, 1])
        self.assertEqual(stats["items"], [1, 0, 0])
        self.assertEqual(stats["ious"], [1.0])
        self.assertEqual((stats["checks_passed"], stats["checks_run"]), (1, 1))


if __name__ == "__main__":
    unittest.main()
