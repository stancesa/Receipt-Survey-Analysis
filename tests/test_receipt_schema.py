import json
import unittest
from decimal import Decimal
from pathlib import Path

from pydantic import ValidationError

from app.receipt_schema import Item, Receipt, ReceiptResponse


class TestReceiptContract(unittest.TestCase):
    def test_synthetic_golden_response(self):
        response = ReceiptResponse(
            request_id="example", file_name="example.png", request_received_on=0,
            success=True, image_width=100, image_height=200, pipeline_version="test",
            receipts=[Receipt(total="12.34", items=[Item(description="Milk", amount="12.34")])],
        )
        golden = Path(__file__).parent / "fixtures" / "receipt_response_golden.json"
        self.assertEqual(json.loads(response.model_dump_json()), json.loads(golden.read_text(encoding="utf-8")))

    def test_reference_keys_and_decimal_json(self):
        response = ReceiptResponse(
            request_id="request",
            file_name="receipt.jpg",
            request_received_on=1,
            success=True,
            image_width=300,
            image_height=400,
            pipeline_version="test",
            receipts=[Receipt(
                date="2025-01-02",
                currency="CAD",
                total=Decimal("-1.20"),
                items=[Item(description="Return", amount=Decimal("-1.20"))],
            )],
        )
        result = json.loads(response.model_dump_json())
        self.assertEqual(set(result), {
            "ocr_type", "request_id", "ref_no", "file_name", "request_received_on",
            "success", "image_width", "image_height", "image_rotation",
            "recognition_completed_on", "receipts", "pipeline_version",
            "engine_versions", "processing_time_ms",
        })
        receipt = result["receipts"][0]
        self.assertTrue({
            "merchant_name", "merchant_address", "merchant_phone", "merchant_website",
            "merchant_tax_reg_no", "merchant_company_reg_no", "region", "mall",
            "country", "receipt_no", "date", "time", "items", "currency", "total",
            "subtotal", "tax", "service_charge", "tip", "payment_method",
            "payment_details", "credit_card_type", "credit_card_number", "ocr_text",
            "ocr_confidence", "width", "height", "avg_char_width", "avg_line_height",
            "source_locations",
        }.issubset(receipt))
        self.assertEqual(receipt["total"], "-1.20")
        self.assertEqual(receipt["items"][0]["amount"], "-1.20")
        self.assertEqual(receipt["date"], "2025-01-02")
        self.assertTrue(receipt["needs_review"])

    def test_rejects_float_money_and_out_of_range_confidence(self):
        with self.assertRaises(ValidationError):
            Receipt(total=1.2)
        with self.assertRaises(ValidationError):
            Item(amount=1.2)
        with self.assertRaises(ValidationError):
            Receipt(field_confidence={"total": 1.1})

    def test_source_location_must_be_a_quadrilateral(self):
        point = {"x": 1, "y": 2}
        with self.assertRaises(ValidationError):
            Receipt(source_locations={"total": [[point, point, point]]})
        receipt = Receipt(source_locations={"total": [[point, point, point, point]]})
        self.assertEqual(len(receipt.source_locations["total"][0]), 4)

    def test_rejects_nonexistent_country_and_currency_codes(self):
        with self.assertRaises(ValidationError):
            Receipt(country="ZZ")
        with self.assertRaises(ValidationError):
            Receipt(currency="ZZZ")
        self.assertEqual(Receipt(country="CA", currency="CAD").currency, "CAD")
