"""Experimental local phase-two OCR entry point."""
from __future__ import annotations

import argparse
import sys

from app.receipt_ocr import EasyOcrEngine, EngineUnavailable, OcrEngine, TesseractEngine
from app.receipt_pipeline import analyze_image, redact_ocr_text


def main() -> int:
    parser = argparse.ArgumentParser(description="Run local receipt OCR without survey automation.")
    parser.add_argument("image", help="Local image or PDF path")
    parser.add_argument("--engines", choices=("tesseract", "easyocr", "ensemble"), default="tesseract")
    parser.add_argument("--rectify", action="store_true", help="Try a single-receipt perspective crop")
    parser.add_argument("--no-enhance", action="store_true", help="Use grayscale only")
    parser.add_argument("--orientation", action="store_true", help="Try Tesseract cardinal orientation detection")
    parser.add_argument("--deskew", action="store_true", help="Try small-angle deskew")
    parser.add_argument("--detect-receipts", action="store_true", help="Try multi-receipt segmentation")
    parser.add_argument("--gpu", action="store_true", help="Use GPU for EasyOCR")
    args = parser.parse_args()
    engines: list[OcrEngine] = []
    if args.engines in ("tesseract", "ensemble"):
        engines.append(TesseractEngine())
    if args.engines in ("easyocr", "ensemble"):
        engines.append(EasyOcrEngine(gpu=args.gpu))
    try:
        result = analyze_image(args.image, engines, rectify=args.rectify, enhance=not args.no_enhance,
                               orient=args.orientation, deskew=args.deskew,
                               detect_receipts=args.detect_receipts)
    except (ValueError, OSError, EngineUnavailable, RuntimeError) as exc:
        print(f"Receipt OCR failed: {redact_ocr_text(str(exc))}", file=sys.stderr)
        return 1
    print(result.model_dump_json(indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
