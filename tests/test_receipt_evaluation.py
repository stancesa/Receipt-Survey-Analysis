import unittest
from pathlib import Path
from unittest.mock import patch

from app.receipt_evaluation import field_counts, item_counts, quad_iou, text_errors
from app.receipt_schema import Item, Receipt, ReceiptResponse, ValidationCheck
from benchmark_receipts import _survey_urls_match, benchmark, benchmark_runner, format_runner_report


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

    def test_runner_benchmark_scores_reviewed_fields_and_items_without_content(self):
        annotation = {"fields": {
            "merchant_name": "Example", "date_printed": "25/10/18", "date": "2025-10-18",
            "total": 0, "survey_url": "survey.example.com/path", "store_id": None,
            "items": [{"printed_name": "Tea", "line_total": 3.99}] * 2,
        }}
        prediction = {
            "merchant": "Example", "date": "2025-10-18", "total": 0,
            "best_url": "https://survey.example.com/path",
            "basket": [{"name": "Tea", "price": 3.99}, {"name": "Coffee", "price": 3.99}],
            "identifier_candidates": [], "recognition_warnings": [],
        }
        with patch("main.analyze_only", return_value=prediction):
            stats = benchmark_runner([(Path("example.png"), annotation)])
        self.assertEqual(stats["fields"], {
            "merchant_name": [1, 1], "date_printed": [1, 1], "total": [1, 1],
            "survey_url": [1, 1],
        })
        self.assertEqual(stats["items"], [1, 1, 1])
        report = format_runner_report(stats, vision=False)
        self.assertIn("F1 0.500", report)
        self.assertNotIn("survey.example.com", report)
        self.assertNotIn("Tea", report)

    def test_runner_benchmark_handles_conflicting_identifiers_and_vision_failure(self):
        annotation = {"fields": {"store_id": "42", "survey_identifier": "[REDACTED]"}}
        prediction = {
            "identifier_candidates": [
                {"type": "store_id", "value": "42"},
                {"type": "store_id", "value": None},
            ],
            "recognition_warnings": [], "basket": [],
        }
        with patch("main.analyze_only", return_value=prediction):
            stats = benchmark_runner([(Path("example.png"), annotation)])
        self.assertEqual(stats["fields"], {"store_id": [0, 1]})
        prediction["recognition_warnings"] = ["Vision analysis failed; OCR results retained: error"]
        with patch("main.analyze_only", return_value=prediction):
            with self.assertRaisesRegex(RuntimeError, "Vision analysis failed"):
                benchmark_runner([(Path("example.png"), annotation)], vision=True)

    def test_survey_url_comparison_preserves_case_sensitive_path_and_query(self):
        self.assertTrue(_survey_urls_match("survey.example.com/Start", "https://SURVEY.example.com/Start"))
        self.assertFalse(_survey_urls_match("survey.example.com/Start", "https://survey.example.com/start"))
        self.assertFalse(_survey_urls_match("survey.example.com", "https://survey.example.com/?code=1"))

    def test_runner_benchmark_scores_review_only_vision_url_separately(self):
        annotation = {"fields": {"survey_url": "survey.example.com"}}
        prediction = {
            "best_url": "", "vision_url_candidates": ["https://survey.example.com"],
            "identifier_candidates": [], "basket": [],
            "recognition_warnings": ["Detailed vision returned incomplete tile responses; results may be incomplete."],
        }
        with patch("main.analyze_only", return_value=prediction):
            stats = benchmark_runner([(Path("example.png"), annotation)], vision=True, vision_detail=True)
        self.assertEqual(stats["fields"]["survey_url"], [0, 1])
        self.assertEqual(stats["fields"]["survey_url_in_vision_candidates"], [1, 1])
        self.assertEqual(stats["partial_samples"], 1)
        self.assertIn("Incomplete tile responses: 1", format_runner_report(stats, vision=True, vision_detail=True))

    def test_runner_benchmark_scores_ocr_text_without_publishing_content(self):
        annotation = {"fields": {}, "ocr_text": "ONE TWO"}
        prediction = {"identifier_candidates": [], "basket": [], "recognition_warnings": [],
                      "ocr_text": "ONE TOO"}
        with patch("main.analyze_only", return_value=prediction) as analyze:
            stats = benchmark_runner([(Path("example.png"), annotation)], score_text=True)
        self.assertTrue(analyze.call_args.kwargs["include_ocr_text"])
        self.assertEqual(stats["text_counts"], [1, 7, 1, 2])
        report = format_runner_report(stats, vision=False)
        self.assertIn("CER 0.143, WER 0.500", report)
        self.assertNotIn("ONE", report)

    def test_runner_benchmark_scores_vision_transcription_separately(self):
        annotation = {"fields": {}, "ocr_text": "ONE TWO"}
        prediction = {"identifier_candidates": [], "basket": [], "recognition_warnings": [],
                      "ocr_text": "ONE TOO", "vision_transcription": "ONE TWO"}
        with patch("main.analyze_only", return_value=prediction):
            stats = benchmark_runner([(Path("example.png"), annotation)],
                                     score_text=True, vision_transcribe=True)
        report = format_runner_report(stats, vision=False)
        self.assertIn("Tesseract OCR text: CER 0.143", report)
        self.assertIn("vision transcription: CER 0.000", report)
        self.assertNotIn("ONE", report)


if __name__ == "__main__":
    unittest.main()
