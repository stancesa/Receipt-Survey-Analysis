"""
Core orchestration utilities for the receipt→survey pipeline.

This module exposes two public functions:

- analyze_only(...)  → OCR + URL ranking (+ optional preprocessing), no LLM, no autofill
- full_flow(...)     → End-to-end flow (OCR → URL → detect → LLM → autofill),
                       with graceful fallback if two-pass browser API is not available.

Both functions are importable for unit tests and other automation.
"""

from __future__ import annotations

import json
import webbrowser
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from app.ocr import extract_text, extract_metadata_and_urls
from app.receipt_parser import parse_basket
from app.link_finder import pick_best_survey_url
from app.utils import load_user_profile, redact_sensitive_info
from app.receipt_vision import extract_receipt_from_image, merge_receipt_context
from app.receipt_intake import run_receipt_intake

# Optional advanced preprocessing:
try:
    from app.preprocess import preprocess_receipt  # type: ignore
    HAS_PREPROCESS = True
except Exception:
    HAS_PREPROCESS = False


def _ocr_with_optional_preprocess(
    image_path: str,
    use_preprocess: bool,
) -> Tuple[str, List[str], Dict[str, object]]:
    """
    Run OCR, optionally using the advanced preprocessing pipeline.

    Returns:
        raw_text: Redacted OCR text.
        qr_urls:  QR candidates detected during preprocessing (may be empty).
        diagnostics: Image-quality and OCR-selection diagnostics.
    """
    if use_preprocess and HAS_PREPROCESS:
        raw_text, diagnostics = run_receipt_intake(image_path)
        if diagnostics["needs_review"]:
            print(f"Image intake review recommended: {diagnostics['quality']['issues']}; "
                  f"OCR confidence {diagnostics['selected']['mean_confidence']}")
        qr_urls = diagnostics.get("qr_candidates", []) or []
    else:
        raw_text = extract_text(image_path)  # your simple fallback
        qr_urls = []
        diagnostics = {}
    return raw_text, qr_urls, diagnostics


def analyze_only(
    image_path: str,
    *,
    use_preprocess: bool = True,
    use_vision: bool = False,
    print_text: bool = False,
    print_basket: bool = False,
    print_urls: bool = False,
    dump_json: Optional[Path] = None,
    open_url: bool = False,
    logger=None,
) -> Dict[str, object]:
    """
    Analyze a receipt image without invoking LLM or browser autofill.

    Args:
        image_path:     Path to the receipt image.
        use_preprocess: If True and available, run the advanced preprocessing pipeline first.
        print_text:     Print OCR text (redacted).
        print_basket:   Print parsed basket items.
        print_urls:     Print candidate URLs with their ranking score.
        dump_json:      If provided, write a JSON summary to this path.
        open_url:       If True, open the best-ranked URL in the default browser.
        logger:         Optional logger; if None, falls back to print.

    Returns:
        A dictionary containing the parsed metadata and ranking:
        {
          "merchant": str|None, "date": str|None, "transaction_id": str|None,
          "total": float|None, "basket": [...], "urls_scored": [...],
          "best_url": str|None, "ocr_chars": int
        }
    """
    output = logger.info if logger else print
    def log(message: str) -> None:
        output(redact_sensitive_info(message))

    raw_text, qr_urls, intake_diagnostics = _ocr_with_optional_preprocess(image_path, use_preprocess)

    receipt_ctx, urls = extract_metadata_and_urls(image_path, raw_text)
    # Merge QR candidates (if any) with text-extracted URLs
    if qr_urls:
        urls = list(dict.fromkeys(urls + qr_urls))

    receipt_ctx.basket = parse_basket(raw_text)
    vision_warnings: List[str] = []
    if use_vision:
        try:
            vision_ctx = extract_receipt_from_image(image_path, raw_text)
            receipt_ctx, receipt_ctx.basket, vision_warnings = merge_receipt_context(
                receipt_ctx, receipt_ctx.basket, vision_ctx
            )
        except Exception as exc:
            vision_warnings.append(f"Vision analysis failed; OCR results retained: {exc}")

    best_url, scored = pick_best_survey_url(urls, raw_text)
    if not receipt_ctx.basket:
        vision_warnings.append("No purchase items recognized; check that item lines are visible and legible.")
    if scored and not best_url:
        vision_warnings.append("No survey URL could be identified confidently; review the URL candidates.")
    elif not scored:
        vision_warnings.append("No URL candidates recognized; review the receipt image.")

    if print_text:
        log("\n=== OCR TEXT (redacted) ===\n")
        log(raw_text)

    if print_basket:
        log("\n=== PARSED BASKET ===")
        for it in receipt_ctx.basket:
            price = f"{it.price:.2f}" if isinstance(it.price, (int, float)) else str(it.price)
            log(f"- {it.name}  qty={it.qty}  price={price}  cat={it.category}")

    if print_urls:
        log("\n=== URL CANDIDATES (score) ===")
        for u, s in scored:
            log(f"{s:>3}  {u}")

    for warning in vision_warnings:
        log(f"Recognition warning: {warning}")

    log("\n=== SUMMARY ===")
    log(f"Merchant: {receipt_ctx.merchant}")
    log(f"Date:     {receipt_ctx.date}")
    log(f"Txn ID:   {receipt_ctx.transaction_id}")
    log(f"Total:    {receipt_ctx.total}")
    log(f"Top URL:  {best_url or '(none)'}")

    payload: Dict[str, object] = {
        "merchant": receipt_ctx.merchant,
        "date": receipt_ctx.date,
        "transaction_id": receipt_ctx.transaction_id,
        "total": receipt_ctx.total,
        "basket": [
            {"name": it.name, "qty": it.qty, "price": it.price, "category": it.category}
            for it in receipt_ctx.basket
        ],
        "urls_scored": [{"url": u, "score": s} for (u, s) in scored],
        "best_url": best_url,
        "ocr_chars": len(raw_text or ""),
        "recognition_warnings": vision_warnings,
        "intake": intake_diagnostics,
    }

    if dump_json:
        dump_json.parent.mkdir(parents=True, exist_ok=True)
        dump_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        log(f"\nWrote JSON to: {dump_json}")

    if open_url and best_url:
        log(f"\nOpening {best_url} ...")
        webbrowser.open(best_url)

    return payload


def full_flow(
    image_path: str,
    *,
    use_preprocess: bool = True,
    use_vision: bool = False,
    logger=None,
) -> None:
    """
    Full pipeline: OCR → pick URL → detect questions (if available) → LLM answers → autofill.

    Behavior:
        - Uses two-pass browser API (detect_questions/apply_answers) if present.
        - Otherwise falls back to single-call run_survey(best_url, SurveyAnswers({})).

    Args:
        image_path:     Path to the receipt image.
        use_preprocess: If True and available, run the advanced preprocessing pipeline first.
        logger:         Optional logger for status messages.
    """
    from app.schema import SurveyAnswers
    from app.browser import run_survey

    output = logger.info if logger else print
    def log(message: str) -> None:
        output(redact_sensitive_info(message))

    raw_text, qr_urls, intake_diagnostics = _ocr_with_optional_preprocess(image_path, use_preprocess)

    receipt_ctx, urls = extract_metadata_and_urls(image_path, raw_text)
    if qr_urls:
        urls = list(dict.fromkeys(urls + qr_urls))
    receipt_ctx.basket = parse_basket(raw_text)
    if use_vision:
        try:
            vision_ctx = extract_receipt_from_image(image_path, raw_text)
            receipt_ctx, receipt_ctx.basket, warnings = merge_receipt_context(
                receipt_ctx, receipt_ctx.basket, vision_ctx
            )
            for warning in warnings:
                log(f"Recognition warning: {warning}")
        except Exception as exc:
            log(f"Vision analysis failed; continuing with OCR results: {exc}")

    if not receipt_ctx.basket:
        log("Recognition warning: No purchase items recognized; check that item lines are visible and legible.")
    best_url, scored = pick_best_survey_url(urls, raw_text)
    if not best_url:
        log("No likely survey URL found.")
        log(f"All candidates: {scored}")
        return

    log(f"Chosen survey URL: {best_url}")
    log(f"Other candidates (score): {scored[:5]}")

    try:
        from app.ai_agent import generate_survey_answers
        profile = load_user_profile()

        def answer_factory(questions):
            return generate_survey_answers(profile, receipt_ctx, questions)

        run_survey(best_url, SurveyAnswers(answers={}), answer_factory=answer_factory)
    except Exception as exc:
        log(f"Survey flow failed: {exc}")
        raise
