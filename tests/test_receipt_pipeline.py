import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from app.receipt_input import Page, load_pages
from app.receipt_ocr import (
    EngineUnavailable, Line, TesseractEngine, Token, merge_lines, run_ensemble,
)
from app.receipt_pipeline import analyze_image, redact_ocr_text
from app.receipt_preprocessing import Variant, build_variants
from app.receipt_segmentation import segment_receipts


def token(text, engine, variant, y, confidence=0.8):
    quad = ((10., y), (100., y), (100., y + 10), (10., y + 10))
    return Token(f"{engine}:{variant}:{y}", text, confidence, engine, variant, quad, quad)


class FakeEngine:
    name = "fake"

    def version(self):
        return "test"

    def recognize(self, variant):
        return [token("CARD 4111 1111", self.name, variant.name, 10),
                token("1111 1111", self.name, variant.name, 25)]


class MissingEngine:
    name = "missing"

    def version(self):
        raise EngineUnavailable("not installed")

    def recognize(self, variant):
        raise EngineUnavailable("not installed")


class EmptyEngine:
    name = "empty"

    def version(self):
        return "test"

    def recognize(self, variant):
        return []


class TestReceiptPipeline(unittest.TestCase):
    def test_exif_orientation_and_inverse_geometry(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rotated.jpg"
            image = Image.new("RGB", (40, 20), "white")
            exif = Image.Exif()
            exif[274] = 6
            image.save(path, exif=exif)
            page = load_pages(path)[0]
            self.assertEqual(page.image.shape[:2], (40, 20))
            self.assertEqual((page.original_width, page.original_height), (40, 20))
            _, variants, _ = build_variants(page, target_width=100, enhance=False)
            original = np.array([[5., 7.], [25., 15.]])
            matrix = variants[0].original_to_variant
            points = np.column_stack((original, np.ones(2))) @ matrix.T
            np.testing.assert_allclose(variants[0].to_original(points[:, :2]), original, atol=1e-6)

    def test_tile_offsets_and_duplicate_words(self):
        image = np.zeros((3000, 1000), dtype=np.uint8)
        variant = Variant("gray", image, np.eye(3), 0)
        def result(top):
            return {"text": ["TOTAL"], "conf": ["90"], "left": [10],
                    "top": [top], "width": [50], "height": [20]}
        # The second tile begins at y=1320; both passes observe the same word.
        with patch("app.receipt_ocr.pytesseract.image_to_data",
                   side_effect=[result(1400), result(80), result(100)]) as mocked:
            tokens = TesseractEngine().recognize(variant)
        self.assertEqual(mocked.call_count, 3)
        self.assertEqual(len(tokens), 2)
        self.assertEqual(tokens[0].original_quad[0], (10., 1400.))
        self.assertEqual(tokens[1].original_quad[0], (10., 2740.))

    def test_perspective_crop_tracks_original_coordinates(self):
        image = np.full((300, 240, 3), 255, dtype=np.uint8)
        page = Page(image, 0, 240, 300, np.eye(3))
        quad = np.array([[30, 20], [200, 30], [20, 270], [210, 280]], dtype=np.float32)
        with patch("app.receipt_preprocessing.crop_to_receipt_border",
                   return_value=(np.zeros((250, 190, 3), dtype=np.uint8), quad)):
            _, variants, _ = build_variants(page, rectify=True, target_width=190, enhance=False)
        matrix = variants[0].original_to_variant
        point = np.array([[30., 20., 1.]]) @ matrix.T
        point = point[:, :2] / point[:, 2:]
        np.testing.assert_allclose(variants[0].to_original(point), [[30, 20]], atol=1e-4)

    def test_cardinal_orientation_tracks_original_coordinates(self):
        page = Page(np.full((80, 120, 3), 255, dtype=np.uint8), 0, 120, 80, np.eye(3))
        with patch("app.receipt_preprocessing.pytesseract.image_to_osd",
                   return_value={"rotate": 90, "orientation_conf": 12}):
            _, variants, warnings = build_variants(page, orient=True, target_width=80, enhance=False)
        self.assertNotIn("orientation_detection_uncertain", warnings)
        self.assertEqual(variants[0].image.shape, (120, 80))
        point = np.array([[60., 10., 1.]]) @ variants[0].original_to_variant.T
        np.testing.assert_allclose(variants[0].to_original(point[:, :2]), [[60, 10]], atol=1e-6)

    def test_deskew_corrects_sloped_line_and_tracks_coordinates(self):
        import cv2
        image = np.full((300, 400, 3), 255, dtype=np.uint8)
        cv2.line(image, (40, 100), (360, 140), (0, 0, 0), 2)
        page = Page(image, 0, 400, 300, np.eye(3))
        _, variants, warnings = build_variants(page, deskew=True, target_width=400, enhance=False)
        self.assertNotIn("deskew_uncertain", warnings)
        endpoints = np.array([[40., 100., 1.], [360., 140., 1.]]) @ variants[0].original_to_variant.T
        self.assertLess(abs(endpoints[0, 1] - endpoints[1, 1]), 3)
        np.testing.assert_allclose(variants[0].to_original(endpoints[:, :2]),
                                   [[40, 100], [360, 140]], atol=1e-5)

    def test_multipage_pdf_and_heic_ingestion(self):
        try:
            import pymupdf
            from pillow_heif import register_heif_opener
        except ImportError:
            self.skipTest("Optional PDF and HEIC dependencies are not installed")
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            pdf = directory / "pages.pdf"
            with pymupdf.open() as document:
                document.new_page(width=72, height=144)
                document.new_page(width=144, height=72)
                document.save(str(pdf))
            pages = load_pages(pdf, pdf_dpi=72)
            self.assertEqual([(p.original_width, p.original_height) for p in pages], [(72, 144), (144, 72)])
            self.assertEqual([p.page_index for p in pages], [0, 1])
            with self.assertRaises(ValueError):
                load_pages(pdf, pdf_dpi=72, max_pages=1)
            with self.assertRaises(ValueError):
                load_pages(pdf, pdf_dpi=72, max_total_pixels=15_000)
            register_heif_opener()
            heic = directory / "image.heic"
            Image.new("RGB", (40, 20), "white").save(heic, format="HEIF")
            page = load_pages(heic)[0]
            self.assertEqual((page.original_width, page.original_height), (40, 20))

    def test_multiple_receipts_have_original_page_coordinates(self):
        image = np.full((400, 600, 3), 20, dtype=np.uint8)
        image[40:360, 60:180] = 235
        image[30:370, 340:480] = 235
        page = Page(image, 0, 600, 400, np.eye(3))
        segments = segment_receipts(page)
        self.assertEqual(len(segments), 2)
        origins = []
        for segment in segments:
            inverse = np.linalg.inv(segment.original_to_image)
            origin = inverse @ np.array([0., 0., 1.])
            origins.append(tuple(origin[:2]))
        origins.sort()
        self.assertGreater(origins[0][0], 0)
        self.assertGreater(origins[1][0], 300)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "two.png"
            Image.fromarray(image).save(path)
            result = analyze_image(path, [FakeEngine()], enhance=False, detect_receipts=True)
        self.assertEqual(len(result.receipts), 2)
        self.assertTrue(all("doc" in receipt.source_locations for receipt in result.receipts))

    def test_line_voting_selects_agreement_without_concatenation(self):
        lines = [
            Line((token("TOTAL 9.02", "a", "gray", 10),)),
            Line((token("TOTAL 9.02", "b", "gray", 11),)),
            Line((token("TOTAL 8.02", "a", "binary", 10, .99),)),
            Line((token("TAX 1.04", "a", "gray", 30),)),
        ]
        merged = merge_lines(lines)
        self.assertEqual([line.selected.text for line in merged], ["TOTAL 9.02", "TAX 1.04"])
        self.assertEqual(len(merged[0].alternatives), 2)

    def test_missing_engine_is_reported_and_all_missing_fails(self):
        variant = Variant("gray", np.zeros((10, 10), dtype=np.uint8), np.eye(3), 0)
        lines, warnings = run_ensemble([variant], [MissingEngine(), FakeEngine()])
        self.assertTrue(lines)
        self.assertIn("not installed", warnings[0])
        with self.assertRaises(EngineUnavailable):
            run_ensemble([variant], [MissingEngine()])

    def test_pipeline_redacts_pan_across_lines_and_marks_incomplete(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "receipt.png"
            Image.new("RGB", (600, 800), "white").save(path)
            result = analyze_image(path, [FakeEngine()], enhance=False)
        receipt = result.receipts[0]
        self.assertNotIn("4111", receipt.ocr_text)
        self.assertIn("[REDACTED_CREDIT_CARD]", receipt.ocr_text)
        self.assertTrue(receipt.needs_review)
        self.assertIn("structured_field_parsing_unavailable", receipt.review_reasons)
        self.assertNotIn("4111", result.model_dump_json())
        self.assertEqual(result.engine_versions, {"fake": "test"})

    def test_redaction_handles_more_than_nineteen_digits(self):
        self.assertEqual(redact_ocr_text("1234 5678 9012 3456 7890"), "[REDACTED_CREDIT_CARD]")

    def test_empty_ocr_is_not_reported_as_success(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "blank.png"
            Image.new("RGB", (600, 800), "white").save(path)
            result = analyze_image(path, [EmptyEngine()], enhance=False)
        self.assertFalse(result.success)
        self.assertIn("no_text_recognized", result.receipts[0].review_reasons)

    def test_tesseract_end_to_end_on_synthetic_image(self):
        try:
            TesseractEngine().version()
        except EngineUnavailable:
            self.skipTest("Tesseract is not installed")
        try:
            font = ImageFont.truetype("arial.ttf", 48)
        except OSError:
            try:
                font = ImageFont.truetype("DejaVuSans.ttf", 48)
            except OSError:
                self.skipTest("No suitable test font is installed")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "synthetic.png"
            image = Image.new("RGB", (800, 200), "white")
            ImageDraw.Draw(image).text((40, 50), "TOTAL 12.34", font=font, fill="black")
            image.save(path)
            result = analyze_image(path, [TesseractEngine()], enhance=False)
        self.assertTrue(result.success)
        self.assertIn("TOTAL", result.receipts[0].ocr_text.upper())
        self.assertIn("12.34", result.receipts[0].ocr_text)


if __name__ == "__main__":
    unittest.main()
