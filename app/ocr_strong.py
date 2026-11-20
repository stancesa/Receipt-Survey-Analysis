# app/ocr_strong.py
from __future__ import annotations
import cv2
import numpy as np
from typing import List, Tuple
from PIL import Image
import pytesseract

# Optional (better binarization)
try:
    from skimage.filters import threshold_sauvola
    HAS_SAUVOLA = True
except Exception:
    HAS_SAUVOLA = False

# ---------------- basics ----------------

def _pil(img: np.ndarray) -> Image.Image:
    if img.ndim == 2:
        return Image.fromarray(img)
    return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

def _tess(img: np.ndarray, cfg: str) -> str:
    return pytesseract.image_to_string(_pil(img), config=cfg, lang="eng")

def _binarize_variants(gray: np.ndarray) -> List[np.ndarray]:
    out = []

    # Adaptive Gaussian
    for (blk, C) in [(31,10), (35,15), (25,10)]:
        b = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                  cv2.THRESH_BINARY, blk, C)
        out.append(b)

    # Sauvola (if available)
    if HAS_SAUVOLA:
        for w in [25, 33, 41]:
            R = 128
            thr = threshold_sauvola(gray, window_size=w, k=0.2, r=R)
            b = (gray > thr).astype(np.uint8) * 255
            out.append(b)

    # Otsu on autoleveled contrast
    g2 = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
    _, b_otsu = cv2.threshold(g2, 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    out.append(b_otsu)

    # Dedup shapes
    uniq = []
    seen = set()
    for m in out:
        key = (m.shape[0], m.shape[1], int(m.mean()))
        if key not in seen:
            uniq.append(m)
            seen.add(key)
    return uniq

def _rotations(img: np.ndarray) -> List[np.ndarray]:
    rots = [img]
    for k in [1, 2, 3]:  # 90, 180, 270
        rots.append(np.ascontiguousarray(np.rot90(img, k)))
    return rots

def _upscale_if_small(gray: np.ndarray) -> np.ndarray:
    h, w = gray.shape[:2]
    mx = max(h, w)
    if mx < 1200:
        scale = 2.0
    elif mx < 1800:
        scale = 1.5
    else:
        scale = 1.0
    return cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC) if scale != 1.0 else gray

# --------------- tiling pass (optional) ---------------

def _tile_ocr(gray_or_bin: np.ndarray, cfg: str, tiles: Tuple[int,int]=(2,3)) -> str:
    """
    Split into tiles and OCR each tile; useful when global binarization misses parts.
    """
    if gray_or_bin.ndim == 3:
        g = cv2.cvtColor(gray_or_bin, cv2.COLOR_BGR2GRAY)
    else:
        g = gray_or_bin
    H, W = g.shape[:2]
    th, tw = H // tiles[0], W // tiles[1]
    parts: List[str] = []
    for r in range(tiles[0]):
        for c in range(tiles[1]):
            y0, y1 = r*th, (r+1)*th if r < tiles[0]-1 else H
            x0, x1 = c*tw, (c+1)*tw if c < tiles[1]-1 else W
            patch = g[y0:y1, x0:x1]
            parts.append(pytesseract.image_to_string(_pil(patch), config=cfg, lang="eng"))
    return "\n".join(parts)

# --------------- scoring heuristic ---------------

def _score(text: str) -> int:
    s = 0
    L = len(text)
    s += min(L, 5000)
    t = text.lower()
    # common receipt tokens
    for key, pts in [
        ("http", 600), ("www.", 400),
        ("total", 200), ("subtotal", 150), ("tax", 120),
        ("receipt", 100), ("store", 80), ("cashier", 60),
        ("date", 60), ("invoice", 60), ("transaction", 60),
    ]:
        if key in t:
            s += pts
    # numbers density (helps for totals)
    digits = sum(ch.isdigit() for ch in text)
    s += min(digits*2, 300)
    return s

# --------------- main API ---------------

def ocr_robust_from_arrays(clean_gray: np.ndarray, binary_final: np.ndarray) -> str:
    """
    Try multiple rotations, binarizers, PSMs, and a tiling pass.
    Return best-scoring OCR string.
    """
    # Upscale early
    clean = _upscale_if_small(clean_gray)
    binA = _upscale_if_small(binary_final)

    variants = []
    for base in _rotations(clean):
        variants.append(base)
        for b in _binarize_variants(base):
            variants.append(b)

    for base in _rotations(binA):
        variants.append(base)
        for b in _binarize_variants(base):
            variants.append(b)

    # Dedup by shape + mean
    uniq = []
    seen = set()
    for m in variants:
        key = (m.shape[0], m.shape[1], int(m.mean()))
        if key not in seen:
            uniq.append(m)
            seen.add(key)

    base_cfg = "--oem 1 -l eng -c preserve_interword_spaces=1"
    psms = [6, 4, 3]
    results: List[str] = []

    for img in uniq[:16]:  # cap to keep it fast
        for p in psms:
            cfg = f"{base_cfg} --psm {p}"
            # direct pass
            results.append(_tess(img, cfg))
            # URL-friendly whitelist pass
            wl = r"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789:/\.\-\_\?\=\&\(\)\%\$,#+"
            cfg_wl = f'{base_cfg} --psm {p} -c tessedit_char_whitelist="{wl}"'
            results.append(_tess(img, cfg_wl))
            # quick tiling on psm=6 only (most useful)
            if p == 6 and img.ndim == 2 and min(img.shape[:2]) >= 600:
                results.append(_tile_ocr(img, cfg, tiles=(2,3)))

    best = max(results, key=_score, default="")
    return best
