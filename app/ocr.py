# app/ocr.py
import cv2
import pytesseract
import numpy as np
from PIL import Image
import re
from typing import Dict, List, Tuple

from app.utils import redact_sensitive_info
from app.schema import ReceiptContext, BasketItem

def _pil_from_array(arr: np.ndarray) -> Image.Image:
    if arr.ndim == 2:
        return Image.fromarray(arr)
    return Image.fromarray(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB))

def _tesseract_pass(img: Image.Image, config: str) -> str:
    return pytesseract.image_to_string(img, config=config, lang="eng")

def _try_ocr_many(img_gray: np.ndarray) -> str:
    """
    Run several OCR passes with MULTIPLE binarization strategies.
    
    Key insight: Different receipt images need different preprocessing!
    - Some need aggressive contrast → use CLAHE + smaller block size
    - Some need gentle processing → use simple adaptive threshold
    - Some need both grayscale AND binary
    
    This tries all strategies and returns the best result.
    """
    # 1) Upscale if small
    h, w = img_gray.shape[:2]
    scale = 2.0 if max(h, w) < 1200 else 1.5 if max(h, w) < 1800 else 1.0
    if scale != 1.0:
        img_gray_up = cv2.resize(img_gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    else:
        img_gray_up = img_gray

    # 2) Create MULTIPLE binary variants
    variants = []
    
    # Strategy 1: Conservative adaptive (larger block, small C)
    bin_conservative = cv2.adaptiveThreshold(img_gray_up, 255,
                                            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                            cv2.THRESH_BINARY, 51, 5)
    variants.append(("conservative adaptive", bin_conservative))
    
    # Strategy 2: Standard adaptive (medium block, medium C)
    bin_standard = cv2.adaptiveThreshold(img_gray_up, 255,
                                        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                        cv2.THRESH_BINARY, 35, 10)
    variants.append(("standard adaptive", bin_standard))
    
    # Strategy 3: Aggressive adaptive (smaller block, larger C)
    bin_aggressive = cv2.adaptiveThreshold(img_gray_up, 255,
                                          cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                          cv2.THRESH_BINARY, 25, 15)
    variants.append(("aggressive adaptive", bin_aggressive))
    
    # Strategy 4: Otsu on normalized image
    g_norm = cv2.normalize(img_gray_up, None, 0, 255, cv2.NORM_MINMAX)
    _, bin_otsu = cv2.threshold(g_norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    variants.append(("otsu normalized", bin_otsu))
    
    # Strategy 5: CLAHE + adaptive (for very faded text)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    g_clahe = clahe.apply(img_gray_up)
    bin_clahe = cv2.adaptiveThreshold(g_clahe, 255,
                                     cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY, 41, 8)
    variants.append(("clahe + adaptive", bin_clahe))

    # 3) Try all variants with multiple PSMs and configs
    base_cfg = "--oem 1 -l eng -c preserve_interword_spaces=1"
    psms = [6, 4, 3]  # 6 = uniform text block, 4 = column, 3 = sparse
    candidates = []

    # Also try plain grayscale with different preprocessing
    candidates.append(_tesseract_pass(_pil_from_array(img_gray_up), f"{base_cfg} --psm 6"))
    
    g_norm = cv2.normalize(img_gray_up, None, 0, 255, cv2.NORM_MINMAX)
    candidates.append(_tesseract_pass(_pil_from_array(g_norm), f"{base_cfg} --psm 6"))

    # Try all binary variants
    for variant_name, binary_img in variants:
        for p in psms:
            cfg = f"{base_cfg} --psm {p}"
            candidates.append(_tesseract_pass(_pil_from_array(binary_img), cfg))

    # 4) Character-constrained pass (helps URLs and numbers)
    whitelist = r"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789:/\.\-\_\?\=\&\(\)\%\$,#+"
    for variant_name, binary_img in variants[:2]:  # Just top 2 variants for speed
        cfg_wl = f'{base_cfg} --psm 6 -c tessedit_char_whitelist="{whitelist}"'
        candidates.append(_tesseract_pass(_pil_from_array(binary_img), cfg_wl))

    # 5) Pick the best by heuristic: length & presence of plausible tokens
    def score(t: str) -> int:
        s = 0
        L = len(t)
        s += min(L, 4000)  # Reward longer text (actual content)
        # Penalize too many special chars or fragments
        specials = sum(1 for c in t if not (c.isalnum() or c.isspace() or c in '.,;:-'))
        s -= max(0, specials - 100)  # Allow some punctuation, penalize excessive
        # Reward real receipt words
        if "http" in t or "www." in t: s += 400
        if "Total" in t or "Subtotal" in t or "Tax" in t: s += 200
        if "Store" in t or "Receipt" in t: s += 100
        if "$" in t or "€" in t or "£" in t: s += 100
        # Penalize gibberish patterns
        if "————" in t or t.count("—") > 5: s -= 500
        if "oooo" in t or "iiii" in t: s -= 300
        return s

    best = max(candidates, key=score, default="")
    return best


def _load_bgr(image_path: str):
    img = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        img = cv2.imread(image_path)  # fallback
    return img

def preprocess_for_ocr(img_bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    # deskew-ish via threshold + morphology (kept simple)
    blur = cv2.GaussianBlur(gray, (3,3), 0)
    thr = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    return thr

def decode_qr_codes(img_bgr: np.ndarray) -> List[str]:
    # Try OpenCV QRCodeDetector
    detector = cv2.QRCodeDetector()
    urls = []
    data, points, _ = detector.detectAndDecode(img_bgr)
    if data:
        urls.append(data.strip())

    # Multi-detect (OpenCV has detectAndDecodeMulti in newer versions)
    if hasattr(detector, "detectAndDecodeMulti"):
        _, decoded_info, _, _ = detector.detectAndDecodeMulti(img_bgr)
        for d in decoded_info or []:
            if d and d not in urls:
                urls.append(d.strip())

    # Fallback to pyzbar if installed
    try:
        from pyzbar.pyzbar import decode
        for sym in decode(img_bgr):
            payload = sym.data.decode("utf-8", errors="ignore").strip()
            if payload and payload not in urls:
                urls.append(payload)
    except Exception:
        pass

    return urls

_URL_RE = re.compile(
    r'(?<![\w@.-])((?:https?://|www\.)[^\s<>"\)\]]+|'
    r'(?:[a-z0-9](?:[a-z0-9-]*[a-z0-9])?\.)+[a-z]{2,}'
    r'(?:[/?#][^\s<>"\)\]]*)?)(?![\w@]|\.\s+[a-z]{2}\b)', re.IGNORECASE
)
_MERCHANT_RE = re.compile(r"(?i)\b(?:store|merchant|retailer|company)\s*:\s*(.+)")
_DATE_RE = re.compile(r"(?i)(\d{2,4}[/-]\d{1,2}[/-]\d{1,2})")
_TOTAL_RE = re.compile(r"(?i)\btotal\s*\$?\s*([0-9]+\.[0-9]{2})")
_IDENTIFIER_RE = re.compile(
    r"(?i)^\s*(?P<label>"
    r"(?:store|location|receipt|transaction|trans|terminal|register)\s*(?:id\b|number\b|no\.?(?=\s|:|#)|#)"
    r"|(?:survey|invitation|entry)\s*(?:code\b|id\b|number\b|#)|code\b|tc\b"
    r")\s*[:#]?\s*(?P<value>.*?)\s*$"
)


def extract_identifier_candidates(raw_text: str) -> list[dict[str, str | None]]:
    """Find explicitly labeled identifiers without exposing redacted values."""
    lines = redact_sensitive_info(raw_text).splitlines()
    candidates: list[dict[str, str | None]] = []
    for index, line in enumerate(lines):
        match = _IDENTIFIER_RE.fullmatch(line)
        if not match:
            continue
        label = match.group("label").lower()
        if label == "code":
            context = " ".join(lines[max(0, index - 6):index + 7]).lower()
            if not any(hint in context for hint in ("survey", "feedback", "tell us", "how we did")):
                continue
        if label.startswith(("transaction", "trans", "tc")):
            kind = "transaction_id"
        elif label.startswith("store"):
            kind = "store_id"
        elif label.startswith("location"):
            kind = "location_id"
        elif label.startswith("receipt"):
            kind = "receipt_id"
        elif label.startswith("terminal"):
            kind = "terminal_id"
        elif label.startswith("register"):
            kind = "register_id"
        elif label == "code":
            kind = "survey_code"
        else:
            prefix = label.split()[0]
            suffix = "code" if "code" in label else "id" if "id" in label else "number"
            kind = f"{prefix}_{suffix}"
        value = match.group("value")
        if "[REDACTED_" in value:
            candidate = {"type": kind, "value": None, "status": "withheld"}
        elif (len(value) <= 64 and re.search(r"\d", value)
              and re.fullmatch(r"(?:[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*|[0-9]+(?:[ -][0-9]+)+)", value)):
            candidate = {"type": kind, "value": value, "status": "needs_review"}
        else:
            continue
        if candidate not in candidates:
            candidates.append(candidate)
    return candidates

def extract_text(image_path: str) -> str:
    img_bgr = _load_bgr(image_path)
    if img_bgr is None:
        raise ValueError("Failed to load image.")
    prep = preprocess_for_ocr(img_bgr)
    pil_img = Image.fromarray(prep)
    cfg = "--oem 3 --psm 6"
    text = pytesseract.image_to_string(pil_img, config=cfg)
    return redact_sensitive_info(text)

def extract_text_robust(clean_for_ocr: np.ndarray, binary_final: np.ndarray) -> str:
    """
    Try both cleaned grayscale and binary; return the better OCR result.
    """
    t1 = _try_ocr_many(clean_for_ocr)
    t2 = _try_ocr_many(binary_final)
    return t1 if len(t1) >= len(t2) else t2

def extract_metadata_and_urls(image_path: str, raw_text: str) -> Tuple[ReceiptContext, List[str]]:
    img_bgr = _load_bgr(image_path)
    qr_urls = decode_qr_codes(img_bgr)

    urls = list(dict.fromkeys(qr_urls + extract_text_urls(raw_text)))

    merchant = None
    m = _MERCHANT_RE.search(raw_text)
    if m: merchant = m.group(1).strip()

    transaction_candidates = [
        candidate for candidate in extract_identifier_candidates(raw_text)
        if candidate["type"] == "transaction_id"
    ]
    transaction_ids = {candidate["value"] for candidate in transaction_candidates}
    txn = next(iter(transaction_ids)) if len(transaction_ids) == 1 else None

    date = None
    m = _DATE_RE.search(raw_text)
    if m: date = m.group(1).strip()

    total = None
    m = _TOTAL_RE.search(raw_text)
    if m:
        try: total = float(m.group(1))
        except: pass

    ctx = ReceiptContext(merchant=merchant, date=date, transaction_id=txn, total=total, basket=[])

    return ctx, urls


def extract_text_urls(raw_text: str) -> List[str]:
    urls = []
    for match in _URL_RE.finditer(raw_text):
        url = match.group(1).rstrip(").,;")
        if not url.lower().startswith(("http://", "https://")):
            url = "https://" + url
        if url not in urls:
            urls.append(url)
    return urls