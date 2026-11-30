"""Confidence-driven receipt image intake.

This module keeps image assessment, recovery transforms, OCR, and selection in
one auditable pipeline.  It never overwrites the source image and returns the
metrics needed to request a retake or to improve the pipeline with examples.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Iterable

import cv2
import numpy as np
import pytesseract

from app.preprocess import (
    adaptive_binarize,
    apply_clahe,
    imread_any,
    lift_shadows,
    normalize_illumination,
    preprocess_receipt,
)
from app.utils import redact_sensitive_info


@dataclass(frozen=True)
class ImageQuality:
    focus: float
    dark_fraction: float
    highlight_fraction: float
    contrast: float
    usable: bool
    issues: tuple[str, ...]


@dataclass(frozen=True)
class OcrCandidate:
    variant: str
    psm: int
    text: str
    mean_confidence: float
    token_count: int
    score: float


def assess_image_quality(image: np.ndarray) -> ImageQuality:
    """Assess capture quality without applying irreversible preprocessing."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    focus = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    dark_fraction = float(np.mean(gray < 35))
    highlight_fraction = float(np.mean(gray > 245))
    contrast = float(np.std(gray))
    issues: list[str] = []
    if min(gray.shape[:2]) < 500:
        issues.append("low_resolution")
    if focus < 45:
        issues.append("blurred")
    if dark_fraction > 0.20:
        issues.append("heavy_shadows")
    if highlight_fraction > 0.70 and contrast < 28:
        issues.append("overexposed")
    if contrast < 20:
        issues.append("low_contrast")
    return ImageQuality(focus, dark_fraction, highlight_fraction, contrast, not issues, tuple(issues))


def _upscale(gray: np.ndarray, min_width: int = 700, max_width: int = 900) -> np.ndarray:
    """Normalize character scale while preventing huge camera originals from dominating OCR."""
    h, w = gray.shape[:2]
    if w > max_width:
        scale = max_width / w
        return cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    if w >= min_width:
        return gray
    scale = min_width / w
    return cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)


def build_ocr_variants(image_path: str) -> tuple[ImageQuality, dict[str, np.ndarray], dict[str, Any]]:
    """Build complementary grayscale/binary variants for OCR.

    The original grayscale is always retained.  Other variants are recovery
    attempts for shadows and uneven light rather than replacements for it.
    """
    source = imread_any(image_path)
    quality = assess_image_quality(source)
    processed = preprocess_receipt(image_path, do_unsharp=False, do_perspective_warp=True)
    original = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY)
    shadow = lift_shadows(original)
    illumination = normalize_illumination(shadow)
    gentle_clahe = apply_clahe(illumination, clip=1.25, grid=(16, 16))
    receipt_gray = cv2.cvtColor(processed["bgr_resized"], cv2.COLOR_BGR2GRAY)
    lower_start = int(receipt_gray.shape[0] * 0.30)

    variants = {
        "original_upscaled": _upscale(original),
        "shadow_recovered": _upscale(gentle_clahe),
        "receipt_rectified": _upscale(processed["clean_for_ocr"]),
        "shadow_adaptive_binary": _upscale(adaptive_binarize(gentle_clahe, block=51, C=5)),
        "rectified_adaptive_binary": _upscale(processed["binary_final"]),
        # Survey instructions and QR codes generally live near the footer. OCR
        # this separately: it gives Tesseract a coherent layout and prevents a
        # low-quality transaction header from lowering a usable survey result.
        "receipt_lower_section": _upscale(receipt_gray[lower_start:]),
    }
    diagnostics = {
        "quality": asdict(quality),
        "receipt_quad_found": processed["quad"] is not None,
        "skew_angle_deg": processed["skew_angle_deg"],
        "qr_candidates": processed["qr_candidates"],
        "variant_shapes": {name: list(image.shape) for name, image in variants.items()},
    }
    return quality, variants, diagnostics


def _ocr_data(image: np.ndarray, config: str) -> dict[str, list[Any]]:
    """OCR long receipts in overlapping bands instead of one enormous page."""
    height, width = image.shape[:2]
    # Tesseract's page layout analysis becomes disproportionately slow on large,
    # tall pages.  Keep a tile near 1.5 MP even when CPU is plentiful: more
    # independent passes are both faster and less prone to layout collapse.
    max_tile_height = max(320, 1_500_000 // max(width, 1))
    if height <= max_tile_height:
        return pytesseract.image_to_data(image, config=config, lang="eng", output_type=pytesseract.Output.DICT)

    # The overlap prevents text at a tile boundary from being cut in half. The
    # duplicate words are less harmful than omitting a total or a survey URL.
    overlap = min(180, max_tile_height // 8)
    merged: dict[str, list[Any]] = {
        "text": [], "conf": [], "block_num": [], "par_num": [], "line_num": [], "page_num": []
    }
    top = 0
    while top < height:
        bottom = min(height, top + max_tile_height)
        data = pytesseract.image_to_data(image[top:bottom], config=config, lang="eng",
                                         output_type=pytesseract.Output.DICT)
        for key in ("text", "conf", "block_num", "par_num", "line_num"):
            merged[key].extend(data[key])
        merged["page_num"].extend([top] * len(data["text"]))
        if bottom == height:
            break
        top = bottom - overlap
    return merged


def _ocr_candidate(name: str, image: np.ndarray, psm: int) -> OcrCandidate:
    config = f"--oem 1 --psm {psm} -c preserve_interword_spaces=1"
    data = _ocr_data(image, config)
    tokens: list[str] = []
    lines: dict[tuple[int, int, int, int], list[str]] = {}
    confidences: list[float] = []
    for token, confidence, page, block, paragraph, line in zip(
        data["text"], data["conf"], data["page_num"], data["block_num"],
        data["par_num"], data["line_num"],
    ):
        token = token.strip()
        try:
            confidence_value = float(confidence)
        except (TypeError, ValueError):
            continue
        if token and confidence_value >= 0:
            tokens.append(token)
            confidences.append(confidence_value)
            lines.setdefault((page, block, paragraph, line), []).append(token)
    text = "\n".join(" ".join(words) for words in lines.values())
    mean_confidence = float(np.mean(confidences)) if confidences else 0.0
    # Reward receipt-bearing signals, but confidence remains the primary metric.
    lower = text.lower()
    receipt_signals = sum(word in lower for word in ("total", "tax", "receipt", "transaction", "www", "http"))
    digit_ratio = sum(char.isdigit() for char in text) / max(len(text), 1)
    score = mean_confidence + min(len(tokens), 80) * 0.7 + receipt_signals * 8 + min(digit_ratio, 0.25) * 20
    return OcrCandidate(name, psm, text, mean_confidence, len(tokens), score)


def _run_ocr_ensemble(variants: dict[str, np.ndarray], psms: Iterable[int] = (4, 6, 11)) -> list[OcrCandidate]:
    return [_ocr_candidate(name, image, psm) for name, image in variants.items() for psm in psms]


def run_receipt_intake(image_path: str) -> tuple[str, dict[str, Any]]:
    """Run the complete intake process and return redacted text plus diagnostics."""
    quality, variants, diagnostics = build_ocr_variants(image_path)
    candidates = _run_ocr_ensemble(variants)
    full_page_candidates = [candidate for candidate in candidates if candidate.variant != "receipt_lower_section"]
    best = max(full_page_candidates, key=lambda candidate: candidate.score,
               default=OcrCandidate("none", 0, "", 0, 0, 0))
    diagnostics["selected"] = {
        "variant": best.variant,
        "psm": best.psm,
        "mean_confidence": round(best.mean_confidence, 2),
        "score": round(best.score, 2),
    }
    diagnostics["candidates"] = [
        {"variant": candidate.variant, "psm": candidate.psm,
         "mean_confidence": round(candidate.mean_confidence, 2),
         "token_count": candidate.token_count, "score": round(candidate.score, 2)}
        for candidate in sorted(candidates, key=lambda candidate: candidate.score, reverse=True)
    ]
    diagnostics["needs_review"] = bool(quality.issues or best.mean_confidence < 60 or best.token_count < 6)
    return redact_sensitive_info(best.text), diagnostics
