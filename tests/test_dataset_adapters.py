import unittest

from app.dataset_adapters import cord_annotation, sroie_annotation


class TestDatasetAdapters(unittest.TestCase):
    def test_sroie_text_and_fields(self):
        annotation = sroie_annotation(
            "image.jpg", "1,2,3,2,3,4,1,4,STORE, INC\n1,5,3,5,3,7,1,7,TOTAL",
            {"company": "Store", "date": "23/10/2019", "total": "12.34"},
        )
        self.assertEqual(annotation["ocr_text"], "STORE, INC\nTOTAL")
        self.assertEqual(annotation["fields"]["date"], "2019-10-23")
        self.assertEqual(annotation["fields"]["total"], "12.34")

    def test_cord_words_items_and_grouped_prices(self):
        annotation = cord_annotation("image.png", {
            "valid_line": [{"words": [{"text": "Tea"}, {"text": "12.000"}]}],
            "gt_parse": {"menu": [{"nm": "Tea", "price": "12.000"}],
                         "total": {"total_price": "12.000"}},
        })
        self.assertEqual(annotation["ocr_text"], "Tea 12.000")
        self.assertEqual(annotation["fields"]["total"], "12000")
        self.assertEqual(annotation["items"][0]["amount"], "12000")

    def test_ambiguous_price_fails_explicitly(self):
        with self.assertRaises(ValueError):
            cord_annotation("image.png", {
                "valid_line": [], "gt_parse": {"total": {"total_price": "1,23,456"}}
            })


if __name__ == "__main__":
    unittest.main()
