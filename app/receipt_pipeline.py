"""Phase-two local OCR pipeline; structured field parsing is not yet implemented."""
from __future__ import annotations

import re
import time
import uuid
from pathlib import Path

import cv2
import numpy as np

from app.receipt_input import load_pages
from app.receipt_ocr import EngineUnavailable, OcrEngine, run_ensemble
from app.receipt_preprocessing import build_variants
from app.receipt_schema import Point, Receipt, ReceiptResponse
from app.receipt_segmentation import segment_receipts
from app.utils import redact_sensitive_info


_PAN_LIKE = re.compile(r"(?<!\d)(?:\d[\s-]*){12,}\d(?!\d)")
PIPELINE_VERSION = "0.2.0-dev"


def redact_ocr_text(text: str) -> str:
    """Redact digit sequences even when OCR has split them across lines."""
    return redact_sensitive_info(_PAN_LIKE.sub("[REDACTED_CREDIT_CARD]", text))


def analyze_image(path: str | Path, engines: list[OcrEngine], *,
                  rectify: bool = False, enhance: bool = True,
                  target_width: int = 900, pdf_dpi: int = 200,
                  orient: bool = False, deskew: bool = False,
                  detect_receipts: bool = False) -> ReceiptResponse:
    started_ms = time.time_ns() // 1_000_000
    clock = time.perf_counter()
    pages = load_pages(path, pdf_dpi=pdf_dpi)
    if not pages:
        raise ValueError("Input contains no pages")
    timings: dict[str, float] = {"ingestion": (time.perf_counter() - clock) * 1000}
    timings["preprocessing"] = 0.0
    timings["ocr_and_merge"] = 0.0
    receipts: list[Receipt] = []
    regions = []
    clock = time.perf_counter()
    for page in pages:
        segments = segment_receipts(page) if detect_receipts else [page]
        regions.extend((segment, len(segments) > 1) for segment in segments)
    timings["preprocessing"] += (time.perf_counter() - clock) * 1000
    for region_index, (page, segmented) in enumerate(regions):
        clock = time.perf_counter()
        quality, variants, warnings = build_variants(
            page, rectify=rectify, enhance=enhance, target_width=target_width,
            orient=orient, deskew=deskew, region_index=region_index,
        )
        warnings.append("multiple_receipt_segmentation_unverified" if detect_receipts
                        else "multiple_receipt_detection_disabled")
        timings["preprocessing"] += (time.perf_counter() - clock) * 1000
        clock = time.perf_counter()
        lines, engine_warnings = run_ensemble(variants, engines)
        timings["ocr_and_merge"] += (time.perf_counter() - clock) * 1000
        text = redact_ocr_text("\n".join(line.selected.text for line in lines))
        confidence_values = [token.confidence for line in lines for token in line.selected.tokens]
        confidence = (100 * sum(confidence_values) / len(confidence_values)) if confidence_values else None
        height, width = page.image.shape[:2]
        corners = np.array([[0, 0], [width, 0], [width, height], [0, height]],
                           dtype=np.float64).reshape(-1, 1, 2)
        original = cv2.perspectiveTransform(corners, np.linalg.inv(page.original_to_image)).reshape(-1, 2)
        doc_quad = tuple(Point(x=float(x), y=float(y)) for x, y in original)
        reasons = ["structured_field_parsing_unavailable", "confidence_not_calibrated"]
        reasons.extend(quality.issues)
        reasons.extend(warnings)
        reasons.extend(engine_warnings)
        if not text.strip():
            reasons.append("no_text_recognized")
        receipts.append(Receipt(
            page_index=page.page_index,
            width=width,
            height=height,
            ocr_text=text,
            ocr_confidence=confidence,
            source_locations={"doc": [doc_quad]} if segmented else {},
            needs_review=True,
            review_reasons=reasons,
        ))
    versions: dict[str, str] = {}
    for engine in engines:
        try:
            versions[engine.name] = engine.version()
        except EngineUnavailable:
            versions[engine.name] = "unavailable"
    first = pages[0]
    return ReceiptResponse(
        request_id=uuid.uuid4().hex,
        file_name=redact_ocr_text(Path(path).name),
        request_received_on=started_ms,
        recognition_completed_on=time.time_ns() // 1_000_000,
        success=all(bool(receipt.ocr_text and receipt.ocr_text.strip()) for receipt in receipts),
        image_width=first.original_width,
        image_height=first.original_height,
        receipts=receipts,
        pipeline_version=PIPELINE_VERSION,
        engine_versions=versions,
        processing_time_ms=timings,
    )
