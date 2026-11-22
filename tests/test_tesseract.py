# test_tesseract.py
import tempfile
import unittest
from pathlib import Path

import pytesseract
from PIL import Image, ImageDraw


class TestTesseractInstallation(unittest.TestCase):
    def test_reads_known_text(self):
        image = Image.new("RGB", (600, 120), "white")
        ImageDraw.Draw(image).text((10, 40), "Store: Metro #123 Total 12.99", fill="black")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "receipt.png"
            image.save(path)
            text = pytesseract.image_to_string(Image.open(path), config="--psm 6")
        self.assertIn("Metro", text)
        self.assertIn("Total", text)
