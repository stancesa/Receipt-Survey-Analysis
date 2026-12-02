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

from openai import OpenAIError

from app.ocr import extract_identifier_candidates, extract_text, extract_metadata_and_urls
from app.receipt_parser import parse_basket
from app.link_finder import pick_best_survey_url
from app.utils import load_user_profile, redact_sensitive_info
from app.receipt_vision import (
    extract_receipt_details, extract_receipt_from_image, merge_receipt_context, require_local_ollama,
    transcribe_receipt_image,
)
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
            issues = diagnostics["quality"]["issues"] or ("low OCR confidence or too little text",)
            print(f"Image intake review recommended: {issues}; "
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
    use_vision_detail: bool = False,
    use_vision_transcription: bool = False,
    print_text: bool = False,
    include_ocr_text: bool = False,
    print_basket: bool = False,
    print_urls: bool = False,
    dump_json: Optional[Path] = None,
    open_url: bool = False,
    logger=None,
) -> Dict[str, object]:
    """
    Analyze a receipt image without browser autofill; vision is opt-in.

    Args:
        image_path:     Path to the receipt image.
        use_preprocess: If True and available, run the advanced preprocessing pipeline first.
        use_vision_transcription: Separately transcribe local image tiles with Ollama.
        print_text:     Print OCR text (redacted).
        include_ocr_text: Include redacted OCR text in the returned payload for evaluation.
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

    if use_vision_detail and not use_vision:
        raise ValueError("Detailed vision requires vision to be enabled")
    if use_vision_detail or use_vision_transcription:
        require_local_ollama()

    raw_text, qr_urls, intake_diagnostics = _ocr_with_optional_preprocess(image_path, use_preprocess)

    receipt_ctx, urls = extract_metadata_and_urls(image_path, raw_text)
    identifiers = extract_identifier_candidates(raw_text)
    # Merge QR candidates (if any) with text-extracted URLs
    if qr_urls:
        urls = list(dict.fromkeys(urls + qr_urls))

    receipt_ctx.basket = parse_basket(raw_text)
    vision_warnings: List[str] = []
    detail_groups: list[dict[str, object]] = []
    detail_urls: list[str] = []
    vision_transcription: str | None = None
    if use_vision:
        try:
            vision_ctx = extract_receipt_from_image(image_path, raw_text)
            receipt_ctx, receipt_ctx.basket, vision_warnings = merge_receipt_context(
                receipt_ctx, receipt_ctx.basket, vision_ctx
            )
            vision_warnings.append(
                "Vision results are unverified and may be incorrect; check the original receipt."
            )
        except Exception as exc:
            vision_warnings.append(f"Vision analysis failed; OCR results retained: {exc}")

    if use_vision_detail:
        try:
            details = extract_receipt_details(image_path)
            detail_urls = details.survey_urls
            vision_warnings.extend(details.warnings)
            groups = [tile.items for tile in details.tiles if tile.items]
            detail_groups = [
                {"top": tile.top, "bottom": tile.bottom,
                 "items": [{"name": item.name, "qty": item.qty, "price": item.price,
                            "category": item.category} for item in tile.items]}
                for tile in details.tiles if tile.items
            ]
            if groups and all(group == groups[0] for group in groups[1:]):
                receipt_ctx.basket = groups[0]
            elif groups:
                vision_warnings.append(
                    "Detailed vision item groups disagree; previous basket retained. Review each group."
                )
            vision_warnings.append(
                "Detailed vision is unverified; receipt cropping can omit content. Review each item and URL."
            )
        except (ValueError, RuntimeError, OSError, OpenAIError) as exc:
            vision_warnings.append(f"Detailed vision failed; previous results retained: {redact_sensitive_info(str(exc))}")

    if use_vision_transcription:
        try:
            vision_transcription = redact_sensitive_info(transcribe_receipt_image(image_path))
            vision_warnings.append(
                "Local vision transcription is unverified; cropping and tile boundaries may omit text."
            )
        except (ValueError, RuntimeError, OSError) as exc:
            vision_warnings.append(f"Local vision transcription failed: {redact_sensitive_info(str(exc))}")

    best_url, scored = pick_best_survey_url(urls, raw_text)
    if not receipt_ctx.basket:
        vision_warnings.append("No purchase items recognized; check that item lines are visible and legible.")
    if scored and not best_url:
        vision_warnings.append("No survey URL could be identified confidently; review the URL candidates.")
    elif not scored and not detail_urls:
        vision_warnings.append("No URL candidates recognized; review the receipt image.")

    if print_text:
        log("\n=== OCR TEXT (redacted) ===\n")
        log(raw_text)
        if use_vision:
            log("Vision supplements structured fields; the OCR text above is not a vision transcription.")

    if vision_transcription is not None:
        log("\n=== LOCAL VISION TRANSCRIPTION (redacted; unverified) ===\n")
        log(vision_transcription)

    if intake_diagnostics.get("needs_review") and not use_vision_detail:
        log("OCR needs review. For local structured-field assistance, consider "
            "--vision --vision-detail after configuring Ollama; printed OCR text will not change.")

    if print_basket:
        log("\n=== PARSED BASKET ===")
        for it in receipt_ctx.basket:
            price = f"{it.price:.2f}" if isinstance(it.price, (int, float)) else str(it.price)
            log(f"- {it.name}  qty={it.qty}  price={price}  cat={it.category}")

    if print_urls:
        log("\n=== URL CANDIDATES (score) ===")
        for u, s in scored:
            log(f"{s:>3}  {u}")
    if detail_urls:
        log("\n=== VISION SURVEY URL CANDIDATES (unverified; not auto-opened) ===")
        for url in detail_urls:
            log(url)

    for warning in vision_warnings:
        log(f"Recognition warning: {warning}")

    log("\n=== SUMMARY ===")
    log(f"Merchant: {receipt_ctx.merchant}")
    log(f"Date:     {receipt_ctx.date}")
    log(f"Txn ID:   {receipt_ctx.transaction_id}")
    log(f"Total:    {receipt_ctx.total}")
    log(f"Top URL:  {best_url or '(none)'}")
    if identifiers:
        log("\n=== IDENTIFIER CANDIDATES (verify against receipt) ===")
        for candidate in identifiers:
            value = candidate["value"] or "withheld; enter manually from the receipt"
            log(f"{candidate['type']}: {value}")
    if len(detail_groups) > 1 and any(group["items"] != detail_groups[0]["items"] for group in detail_groups[1:]):
        for index, group in enumerate(detail_groups, 1):
            log(f"Detailed vision item group {index}: {group['items']}")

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
        "identifier_candidates": identifiers,
        "ocr_chars": len(raw_text or ""),
        "recognition_warnings": vision_warnings,
        "intake": intake_diagnostics,
    }
    if use_vision_detail:
        payload["vision_url_candidates"] = detail_urls
        payload["vision_detail_item_groups"] = detail_groups
    if use_vision_transcription:
        payload["vision_transcription"] = vision_transcription
    if include_ocr_text:
        payload["ocr_text"] = redact_sensitive_info(raw_text)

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
            log("Recognition warning: Vision results are unverified and may be incorrect; "
                "check the original receipt.")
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
