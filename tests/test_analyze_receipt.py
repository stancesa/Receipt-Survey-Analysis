import unittest
from unittest.mock import patch

import main
from app.ocr import extract_identifier_candidates, extract_metadata_and_urls, extract_text_urls
from app.receipt_vision import VisionDetails, VisionTile
from app.schema import BasketItem, ReceiptContext


class TestAnalyzeReceipt(unittest.TestCase):
    def test_basket_and_printed_survey_in_json(self):
        text = ("PRINGLE CRISP 3.99\nMILK 4.50\nSUBTOTAL 8.49\n"
                "Tell us how we did today! Visit\nstoreopinion.ca")
        qr = "https://pco-optimum.com/offer"
        context = ReceiptContext(None, None, None, None)
        with patch("main._ocr_with_optional_preprocess", return_value=(text, [qr], {})), \
             patch("main.extract_metadata_and_urls", return_value=(context, extract_text_urls(text))):
            result = main.analyze_only("unused")
        self.assertEqual(result["best_url"], "https://storeopinion.ca")
        self.assertEqual([item["name"] for item in result["basket"]], ["PRINGLE CRISP", "MILK"])
        self.assertEqual([item["category"] for item in result["basket"]], ["snacks", "dairy"])

    def test_empty_basket_and_ambiguous_link_are_reported(self):
        context = ReceiptContext(None, None, None, None)
        with patch("main._ocr_with_optional_preprocess", return_value=("", [], {})), \
             patch("main.extract_metadata_and_urls", return_value=(context, ["https://example.com/offer"])):
            result = main.analyze_only("unused")
        self.assertEqual(result["best_url"], "")
        self.assertEqual(len(result["recognition_warnings"]), 2)

    def test_qr_card_like_numbers_are_redacted_from_logs(self):
        context = ReceiptContext(None, None, None, None)
        url = "https://survey.example.com/?code=4111111111111111"
        with patch("main._ocr_with_optional_preprocess", return_value=("", [], {})), \
             patch("main.extract_metadata_and_urls", return_value=(context, [url])), \
             patch("builtins.print") as output:
            main.analyze_only("unused", print_urls=True)
        for call in output.call_args_list:
            self.assertNotIn("4111111111111111", str(call))

    def test_successful_vision_results_are_marked_unverified(self):
        context = ReceiptContext(None, None, None, None)
        vision = ReceiptContext("Example", None, None, None)
        with patch("main._ocr_with_optional_preprocess", return_value=("", [], {})), \
             patch("main.extract_metadata_and_urls", return_value=(context, [])), \
             patch("main.extract_receipt_from_image", return_value=vision):
            result = main.analyze_only("unused", use_vision=True)
        self.assertTrue(any("unverified" in warning for warning in result["recognition_warnings"]))

    def test_low_quality_text_suggests_vision_without_changing_ocr(self):
        context = ReceiptContext(None, None, None, None)
        with patch("main._ocr_with_optional_preprocess",
                   return_value=("rough text", [], {"needs_review": True})), \
             patch("main.extract_metadata_and_urls", return_value=(context, [])), \
             patch("builtins.print") as output:
            result = main.analyze_only("unused", print_text=True, include_ocr_text=True)
        self.assertEqual(result["ocr_text"], "rough text")
        self.assertIn("--vision --vision-detail", str(output.call_args_list))
        self.assertIn("printed OCR text will not change", str(output.call_args_list))

    def test_returned_ocr_text_is_opt_in_and_redacted(self):
        context = ReceiptContext(None, None, None, None)
        with patch("main._ocr_with_optional_preprocess", return_value=("4111111111111111", [], {})), \
             patch("main.extract_metadata_and_urls", return_value=(context, [])), \
             patch("builtins.print"):
            default = main.analyze_only("unused")
            included = main.analyze_only("unused", include_ocr_text=True)
        self.assertNotIn("ocr_text", default)
        self.assertNotIn("4111111111111111", included["ocr_text"])

    def test_analysis_reports_labeled_identifiers_and_withheld_code(self):
        text = ("STORE #: 0042\nTransaction #: 137951\nReceipt ID: A12-34\n"
                "Tell us how we did today! Visit survey.example.com\n"
                "CODE: 1234 5678 9012 3456\n")
        context = ReceiptContext(None, None, None, None)
        with patch("main._ocr_with_optional_preprocess", return_value=(text, [], {})), \
             patch("main.extract_metadata_and_urls", return_value=(context, [])), \
             patch("builtins.print") as output:
            result = main.analyze_only("unused")
        self.assertEqual(result["identifier_candidates"], [
            {"type": "store_id", "value": "0042", "status": "needs_review"},
            {"type": "transaction_id", "value": "137951", "status": "needs_review"},
            {"type": "receipt_id", "value": "A12-34", "status": "needs_review"},
            {"type": "survey_code", "value": None, "status": "withheld"},
        ])
        self.assertNotIn("1234 5678 9012 3456", str(result))
        self.assertNotIn("1234 5678 9012 3456", str(output.call_args_list))

    def test_identifier_candidates_do_not_guess_unlabeled_or_payment_values(self):
        text = ("CODE: 1234\nCARD NUMBER: 123456\nRef #: 123456\n"
                "Store: Example 42\nSTORE ID: 1234 extra words\n")
        self.assertEqual(extract_identifier_candidates(text), [])

    def test_identifier_candidates_preserve_conflicts_and_reject_partial_redactions(self):
        text = ("STORE #: 0012\nSTORE #: 0013\n"
                "Survey code: 1234 5678 9012 3456 AB12\n")
        self.assertEqual(extract_identifier_candidates(text), [
            {"type": "store_id", "value": "0012", "status": "needs_review"},
            {"type": "store_id", "value": "0013", "status": "needs_review"},
            {"type": "survey_code", "value": None, "status": "withheld"},
        ])

    def test_identifiers_keep_distinct_survey_labels(self):
        text = "Location #: 0042\nSurvey ID: S123\nInvitation code: A123\nEntry #: 56"
        self.assertEqual(extract_identifier_candidates(text), [
            {"type": "location_id", "value": "0042", "status": "needs_review"},
            {"type": "survey_id", "value": "S123", "status": "needs_review"},
            {"type": "invitation_code", "value": "A123", "status": "needs_review"},
            {"type": "entry_number", "value": "56", "status": "needs_review"},
        ])

    def test_transaction_number_is_populated_when_explicit_and_unambiguous(self):
        with patch("app.ocr._load_bgr"), patch("app.ocr.decode_qr_codes", return_value=[]):
            context, _ = extract_metadata_and_urls("unused", "Transaction #: 137951")
            ambiguous, _ = extract_metadata_and_urls(
                "unused", "Transaction ID: 137951\nTransaction ID: 137952"
            )
            withheld, _ = extract_metadata_and_urls(
                "unused", "Transaction ID: 137951\nTransaction ID: 1234 5678 9012 3456"
            )
        self.assertEqual(context.transaction_id, "137951")
        self.assertIsNone(ambiguous.transaction_id)
        self.assertIsNone(withheld.transaction_id)

    def test_detailed_vision_candidates_do_not_open_unverified_url(self):
        context = ReceiptContext(None, None, None, None)
        item = BasketItem("Tea", 1.0, 3.99, "other")
        details = VisionDetails([VisionTile(0, 100, [item, item])], ["https://survey.example.com"], [])
        with patch("main.require_local_ollama"), \
             patch("main._ocr_with_optional_preprocess", return_value=("", [], {})), \
             patch("main.extract_metadata_and_urls", return_value=(context, [])), \
             patch("main.extract_receipt_from_image", return_value=ReceiptContext(None, None, None, None)), \
             patch("main.extract_receipt_details", return_value=details), \
             patch("main.webbrowser.open") as open_url:
            result = main.analyze_only("unused", use_vision=True, use_vision_detail=True, open_url=True)
        self.assertEqual([item["name"] for item in result["basket"]], ["Tea", "Tea"])
        self.assertEqual(result["vision_url_candidates"], ["https://survey.example.com"])
        self.assertEqual(result["best_url"], "")
        self.assertFalse(any("No URL candidates recognized" in w for w in result["recognition_warnings"]))
        open_url.assert_not_called()

    def test_detailed_vision_conflicting_item_groups_are_not_merged(self):
        context = ReceiptContext(None, None, None, None)
        details = VisionDetails([
            VisionTile(0, 100, [BasketItem("Tea", 1, 3.99)]),
            VisionTile(75, 175, [BasketItem("Coffee", 1, 4.99)]),
        ], [], [])
        with patch("main.require_local_ollama"), \
             patch("main._ocr_with_optional_preprocess", return_value=("", [], {})), \
             patch("main.extract_metadata_and_urls", return_value=(context, [])), \
             patch("main.extract_receipt_from_image", return_value=ReceiptContext(None, None, None, None)), \
             patch("main.extract_receipt_details", return_value=details):
            result = main.analyze_only("unused", use_vision=True, use_vision_detail=True)
        self.assertEqual(result["basket"], [])
        self.assertEqual(len(result["vision_detail_item_groups"]), 2)
        self.assertTrue(any("item groups disagree" in warning for warning in result["recognition_warnings"]))

    def test_detailed_vision_checks_local_endpoint_before_processing(self):
        with patch("main.require_local_ollama", side_effect=ValueError("not local")), \
             patch("main._ocr_with_optional_preprocess") as ocr:
            with self.assertRaisesRegex(ValueError, "not local"):
                main.analyze_only("unused", use_vision=True, use_vision_detail=True)
        ocr.assert_not_called()

    def test_vision_transcription_is_separate_and_never_used_for_urls(self):
        context = ReceiptContext(None, None, None, None)
        with patch("main.require_local_ollama"), \
             patch("main._ocr_with_optional_preprocess", return_value=("rough text", [], {})), \
             patch("main.extract_metadata_and_urls", return_value=(context, [])), \
             patch("main.transcribe_receipt_image",
                   return_value="Visit https://survey.example.com\n4111111111111111"), \
             patch("main.webbrowser.open") as browser, patch("builtins.print"):
            result = main.analyze_only("unused", use_vision_transcription=True,
                                       include_ocr_text=True, open_url=True)
        self.assertEqual(result["ocr_text"], "rough text")
        self.assertEqual(result["best_url"], "")
        self.assertNotIn("4111111111111111", result["vision_transcription"])
        self.assertIn("unverified", " ".join(result["recognition_warnings"]))
        browser.assert_not_called()

    def test_vision_transcription_failure_is_explicit(self):
        context = ReceiptContext(None, None, None, None)
        with patch("main.require_local_ollama"), \
             patch("main._ocr_with_optional_preprocess", return_value=("", [], {})), \
             patch("main.extract_metadata_and_urls", return_value=(context, [])), \
             patch("main.transcribe_receipt_image", side_effect=ValueError("truncated")), \
             patch("builtins.print"):
            result = main.analyze_only("unused", use_vision_transcription=True)
        self.assertIsNone(result["vision_transcription"])
        self.assertTrue(any("transcription failed" in w for w in result["recognition_warnings"]))
