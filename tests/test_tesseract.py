import shutil

import pytest
from PIL import Image, ImageDraw
import pytesseract


@pytest.mark.skipif(shutil.which("tesseract") is None, reason="Tesseract executable not installed")
def test_tesseract_recognizes_synthetic_receipt():
    image = Image.new("RGB", (800, 160), "white")
    ImageDraw.Draw(image).text((20, 40), "Store: Metro Total 12.99", fill="black", font_size=36)
    text = pytesseract.image_to_string(image, config="--psm 6")
    assert "Metro" in text
    assert "12.99" in text
