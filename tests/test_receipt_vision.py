import base64
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from app.receipt_vision import (
    _image_data_url, _review_url, extract_receipt_details, extract_receipt_from_image,
    merge_receipt_context, require_local_ollama, transcribe_receipt_image,
)
from app.schema import BasketItem, ReceiptContext


class TestVisionRequest(unittest.TestCase):
    def test_local_request_limits_ocr_hint_and_uses_receipt_focus(self):
        create = Mock(return_value=SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content='{"basket": []}'))]
        ))
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        with patch("app.receipt_vision.create_llm_client", return_value=client), \
             patch("app.receipt_vision.get_llm_settings",
                   return_value=("ollama", "http://localhost:11434/v1", "model")), \
             patch("app.receipt_vision._image_data_url", return_value="image") as image_url:
            extract_receipt_from_image("receipt.jpg", "x" * 12000)
        image_url.assert_called_once_with("receipt.jpg", focus_receipt=True)
        request = create.call_args.kwargs
        self.assertEqual(request["messages"][1]["content"][0]["text"], "OCR text:\n" + "x" * 3000)
        self.assertEqual(request["extra_body"], {"think": False})

    def test_focused_image_falls_back_to_full_image_without_boundary(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "image.png"
            Image.new("RGB", (400, 800), "white").save(path)
            with patch("app.preprocess.crop_to_receipt_border", side_effect=lambda image: (image, None)):
                data_url = _image_data_url(str(path), focus_receipt=True)
            image = Image.open(io.BytesIO(base64.b64decode(data_url.split(",", 1)[1])))
            self.assertEqual(image.size, (400, 800))

    def test_focused_image_uses_detected_crop_and_bounds_size(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "image.png"
            Image.new("RGB", (400, 800), "white").save(path)
            crop = np.full((2000, 500, 3), 255, dtype=np.uint8)
            with patch("app.preprocess.crop_to_receipt_border", return_value=(crop, np.zeros((4, 2)))):
                data_url = _image_data_url(str(path), focus_receipt=True)
            image = Image.open(io.BytesIO(base64.b64decode(data_url.split(",", 1)[1])))
            self.assertEqual(image.size, (300, 1200))

    def test_detailed_vision_tiles_retains_items_urls_and_incomplete_warning(self):
        contents = [
            '{"items":[{"name":"Tea","price":"3.99"},{"name":"Tea","price":"3.99"}],"survey_url":null}',
            '{"items":[],"survey_url":"survey.example.com"}',
            '{}',
        ]
        responses = [SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])
                     for text in contents]
        create = Mock(side_effect=responses)
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        with patch("app.receipt_vision.create_llm_client", return_value=client), \
             patch("app.receipt_vision.get_llm_settings",
                   return_value=("ollama", "http://127.0.0.1:11434/v1", "model")), \
             patch("app.receipt_vision._receipt_image", return_value=Image.new("RGB", (400, 1000))):
            details = extract_receipt_details("unused")
        self.assertEqual([(tile.top, tile.bottom) for tile in details.tiles],
                         [(0, 500), (375, 875), (750, 1000)])
        self.assertEqual([item.name for item in details.tiles[0].items], ["Tea", "Tea"])
        self.assertEqual(details.survey_urls, ["https://survey.example.com"])
        self.assertTrue(any("incomplete tile responses" in warning for warning in details.warnings))
        self.assertEqual(create.call_count, 3)

    def test_detailed_vision_rejects_nonlocal_endpoint(self):
        with patch("app.receipt_vision.get_llm_settings",
                   return_value=("key", "https://example.com:11434/v1", "model")):
            with self.assertRaisesRegex(ValueError, "requires local Ollama"):
                require_local_ollama()

    def test_detailed_vision_rejects_excess_tiles_before_model_request(self):
        with patch("app.receipt_vision.get_llm_settings",
                   return_value=("ollama", "http://127.0.0.1:11434/v1", "model")), \
             patch("app.receipt_vision._receipt_image", return_value=Image.new("RGB", (1, 100000))), \
             patch("app.receipt_vision.create_llm_client") as create_client:
            with self.assertRaisesRegex(ValueError, "more than 12 image tiles"):
                extract_receipt_details("unused")
        create_client.assert_not_called()

    def test_detailed_vision_rejects_invalid_item_price(self):
        response = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(
            content='{"items":[{"name":"Tea","price":true}],"survey_url":null}'
        ))])
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=Mock(return_value=response))))
        with patch("app.receipt_vision.get_llm_settings",
                   return_value=("ollama", "http://localhost:11434/v1", "model")), \
             patch("app.receipt_vision._receipt_image", return_value=Image.new("RGB", (10, 10))), \
             patch("app.receipt_vision.create_llm_client", return_value=client):
            with self.assertRaisesRegex(ValueError, "invalid item price"):
                extract_receipt_details("unused")

    def test_vision_url_is_exact_http_url_without_sensitive_values(self):
        self.assertEqual(_review_url("survey.example.com"), "https://survey.example.com")
        for value in ("Use survey.example.com", "https://u:p@survey.example.com",
                      "https://survey.example.com/?code=4111111111111111", "ftp://survey.example.com"):
            self.assertIsNone(_review_url(value))

    def test_local_transcription_tiles_and_redacts_across_boundaries(self):
        responses = [
            io.BytesIO(json.dumps({"done": True, "done_reason": "stop", "response": text}).encode())
            for text in ("ITEM\n4111 1111", "1111 1111\nTHANK YOU")
        ]
        opener = Mock()
        opener.open.side_effect = responses
        with patch("app.receipt_vision.get_llm_settings",
                   return_value=("ollama", "http://127.0.0.1:11434/v1", "model")), \
             patch("app.receipt_vision._receipt_image", return_value=Image.new("RGB", (400, 900))), \
             patch("app.receipt_vision.build_opener", return_value=opener) as build:
            text = transcribe_receipt_image("unused")
        self.assertIn("ITEM", text)
        self.assertIn("THANK YOU", text)
        self.assertIn("[REDACTED_CREDIT_CARD]", text)
        self.assertNotIn("4111", text)
        self.assertEqual(opener.open.call_count, 2)
        requests = [json.loads(call.args[0].data) for call in opener.open.call_args_list]
        self.assertEqual([request["keep_alive"] for request in requests], ["1m", 0])
        self.assertTrue(all(request["options"]["num_gpu"] == 0 for request in requests))
        proxy, redirects = build.call_args.args
        self.assertEqual(proxy.proxies, {})
        self.assertIsNone(redirects.redirect_request(None, None, 307, "", {}, "http://example.com"))

    def test_local_transcription_rejects_truncated_response(self):
        response = io.BytesIO(json.dumps(
            {"done": True, "done_reason": "length", "response": "partial"}
        ).encode())
        opener = Mock()
        opener.open.return_value = response
        with patch("app.receipt_vision.get_llm_settings",
                   return_value=("ollama", "http://localhost:11434/v1", "model")), \
             patch("app.receipt_vision._receipt_image", return_value=Image.new("RGB", (10, 10))), \
             patch("app.receipt_vision.build_opener", return_value=opener):
            with self.assertRaisesRegex(ValueError, "truncated"):
                transcribe_receipt_image("unused")

    def test_local_transcription_rejects_remote_before_reading_image(self):
        with patch("app.receipt_vision.get_llm_settings",
                   return_value=("key", "https://example.com:11434/v1", "model")), \
             patch("app.receipt_vision._receipt_image") as load_image:
            with self.assertRaisesRegex(ValueError, "requires local Ollama"):
                transcribe_receipt_image("unused")
        load_image.assert_not_called()


class TestVisionMerge(unittest.TestCase):
    def test_vision_replaces_incorrect_ocr_values_and_basket(self):
        ocr_basket = [BasketItem(name="garbled", qty=1, price=1.0)]
        vision_basket = [BasketItem(name="Milk", qty=1, price=4.5)]
        ocr_context = ReceiptContext(
            merchant="Unknown",
            date="2025-01-01",
            transaction_id=None,
            total=1.0,
            basket=ocr_basket,
        )
        vision_context = ReceiptContext(
            merchant="Fortinos",
            date="2025-10-18",
            transaction_id="12345",
            total=4.5,
            basket=vision_basket,
        )

        context, basket, warnings = merge_receipt_context(
            ocr_context, ocr_basket, vision_context
        )

        self.assertEqual(context.merchant, "Fortinos")
        self.assertEqual(context.date, "2025-10-18")
        self.assertIsNone(context.transaction_id)
        self.assertEqual(context.total, 4.5)
        self.assertEqual(basket, vision_basket)
        self.assertEqual(context.basket, vision_basket)
        self.assertEqual(len(warnings), 5)
        self.assertTrue(any("not confirmed" in warning for warning in warnings))
        self.assertIn("used the vision items", warnings[-1])

    def test_conflicting_vision_transaction_does_not_replace_ocr(self):
        context = ReceiptContext(None, None, "A123", None)
        vision = ReceiptContext(None, None, "B456", None)
        result, _, warnings = merge_receipt_context(context, [], vision)
        self.assertEqual(result.transaction_id, "A123")
        self.assertTrue(any("not confirmed" in warning for warning in warnings))

    def test_matching_vision_transaction_keeps_labeled_ocr_value(self):
        context = ReceiptContext(None, None, "A123", None)
        vision = ReceiptContext(None, None, "A123", None)
        result, _, warnings = merge_receipt_context(context, [], vision)
        self.assertEqual(result.transaction_id, "A123")
        self.assertEqual(warnings, [])

    def test_transaction_identifier_case_difference_requires_review(self):
        context = ReceiptContext(None, None, "A123", None)
        vision = ReceiptContext(None, None, "a123", None)
        result, _, warnings = merge_receipt_context(context, [], vision)
        self.assertEqual(result.transaction_id, "A123")
        self.assertTrue(any("not confirmed" in warning for warning in warnings))

    def test_ocr_fills_fields_vision_leaves_unknown(self):
        ocr_basket = [BasketItem(name="Bread", qty=1, price=3.0)]
        ocr_context = ReceiptContext(
            merchant="Fortinos",
            date="2025-10-18",
            transaction_id="12345",
            total=3.0,
            basket=ocr_basket,
        )
        vision_context = ReceiptContext(
            merchant=None,
            date=None,
            transaction_id=None,
            total=None,
            basket=[],
        )

        context, basket, warnings = merge_receipt_context(
            ocr_context, ocr_basket, vision_context
        )

        self.assertEqual(context.merchant, "Fortinos")
        self.assertEqual(context.total, 3.0)
        self.assertEqual(basket, ocr_basket)
        self.assertEqual(warnings, [])


if __name__ == "__main__":
    unittest.main()
