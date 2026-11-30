import unittest
from unittest.mock import patch

import main
from app.ocr import extract_text_urls
from app.schema import ReceiptContext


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
