import unittest

from app.receipt_vision import merge_receipt_context
from app.schema import BasketItem, ReceiptContext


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
        self.assertEqual(context.transaction_id, "12345")
        self.assertEqual(context.total, 4.5)
        self.assertEqual(basket, vision_basket)
        self.assertEqual(context.basket, vision_basket)
        self.assertEqual(len(warnings), 4)
        self.assertIn("used the vision items", warnings[-1])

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
