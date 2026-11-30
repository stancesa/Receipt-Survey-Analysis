import unittest

from app.link_finder import pick_best_survey_url
from app.ocr import extract_text_urls


class TestSurveyUrls(unittest.TestCase):
    def test_printed_survey_address_beats_unrelated_qr(self):
        text = "Tell us how we did today! Visit\nstoreopinion.ca or call us\nFull contest rules on survey website"
        urls = ["https://pco-optimum.com/4lcGqxs", *extract_text_urls(text)]
        best, scored = pick_best_survey_url(urls, text)
        self.assertEqual(best, "https://storeopinion.ca")
        self.assertEqual(len(scored), 2)

    def test_generic_qr_is_not_automatically_selected(self):
        best, scored = pick_best_survey_url(["https://example.com/offer", "not a url"])
        self.assertEqual(best, "")
        self.assertEqual(len(scored), 1)

    def test_does_not_extract_email_or_truncated_ocr_domain(self):
        self.assertEqual(extract_text_urls("user@example.com storeap.inion. ca"), [])

    def test_survey_url_with_query(self):
        best, _ = pick_best_survey_url(["https://example.com", "https://tell.brand.com/feedback?code=123"])
        self.assertEqual(best, "https://tell.brand.com/feedback?code=123")
        self.assertEqual(extract_text_urls("survey.example.com?code=123"),
                         ["https://survey.example.com?code=123"])