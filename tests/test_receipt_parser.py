import unittest

from app.receipt_parser import parse_basket


class TestReceiptBasket(unittest.TestCase):
    def test_extracts_items_without_treating_totals_as_purchases(self):
        text = ("STORE\n064100123456 PRINGLE CRISP 3.99 H\n"
                "MILK 4.50\nSUBTOTAL 8.49\nTAX 1.04\nTOTAL 9.53\n"
                "CREDIT 9.53")
        items = parse_basket(text)
        self.assertEqual([(item.name, item.price, item.category) for item in items],
                         [("PRINGLE CRISP", 3.99, "snacks"), ("MILK", 4.5, "dairy")])

    def test_does_not_invent_item_from_offer(self):
        self.assertEqual(parse_basket("Get 10,000 points when you spend $100!\n"), [])
