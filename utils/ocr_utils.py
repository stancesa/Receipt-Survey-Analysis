import re
import shutil
from PIL import Image
from app.utils.timing import timeit

try:
    import pytesseract
    TESSERACT_AVAILABLE = shutil.which("tesseract") is not None
except ImportError:
    pytesseract = None
    TESSERACT_AVAILABLE = False


def clean_ocr_text(text: str) -> str:
    """
    Cleans OCR text by removing artifacts, extra whitespace, etc.
    """
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^\w\s.,:/$%-]", "", text)
    return text.strip()


@timeit
def extract_text_from_image(image_path: str, strict: bool = False) -> str:
    """
    Attempts OCR on the image using Tesseract. Fallbacks if unavailable.

    Args:
        image_path (str): Path to image file.
        strict (bool): If True, raises exceptions on failure.

    Returns:
        str: Cleaned OCR text, or fallback message.
    """
    if not TESSERACT_AVAILABLE or pytesseract is None:
        fallback_msg = "[OCR UNAVAILABLE: Tesseract not installed or not in PATH]"
        if strict:
            raise EnvironmentError(fallback_msg)
        return fallback_msg

    try:
        raw_text = pytesseract.image_to_string(Image.open(image_path))
        return clean_ocr_text(raw_text)
    except Exception as e:
        error_msg = f"[OCR FAILED: {e}]"
        if strict:
            raise RuntimeError(error_msg)
        return error_msg
