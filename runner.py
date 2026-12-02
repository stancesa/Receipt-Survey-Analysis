"""
Command-line interface for the receipt→survey pipeline.

Run this from the project root (the folder containing `runner.py` and `app/`):

Analyze only (no LLM/autofill), print OCR & URL scores:
    python runner.py ./samples/receipt.jpg --analyze --print-text --print-urls

Quick summary and open best URL:
    python runner.py ./samples/receipt.jpg --analyze --open-url

Full flow (LLM + Playwright autofill):
    python runner.py ./samples/receipt.jpg --full
"""

from __future__ import annotations

import argparse
import logging
import os
import sqlite3
import sys
from pathlib import Path

import main as pipeline
from app.receipt_archive import MAX_IMAGE_BYTES, create_receipt, initialize_archive
from app.utils import redact_sensitive_info


def _build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    p = argparse.ArgumentParser(
        description="Receipt → survey pipeline (analyze-only or full autofill). "
                    "Run from project root: python runner.py <image> [options]"
    )
    p.add_argument("image", help="Path to receipt image")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--analyze", action="store_true",
                      help="Analyze only (no browser autofill; vision is optional)")
    mode.add_argument("--full", action="store_true",
                      help="Full flow (LLM + browser autofill). Default if neither is set.")

    # Analyze-only options
    p.add_argument("--print-text", action="store_true", help="Print OCR text")
    p.add_argument("--print-basket", action="store_true", help="Print parsed line items")
    p.add_argument("--print-urls", action="store_true", help="Print candidate URLs with scores")
    p.add_argument("--dump-json", type=Path, help="Write a JSON summary to this path")
    p.add_argument("--open-url", action="store_true",
                   help="Open best URL in default browser (analyze mode)")
    p.add_argument("--archive-db", type=Path,
                   help="Opt in to storing JSON and the original image in a local SQLite archive (analyze mode)")
    p.add_argument("--confirm-no-pan", action="store_true",
                   help="Confirm the original image contains no full card number")

    # Shared
    ocr_mode = p.add_mutually_exclusive_group()
    ocr_mode.add_argument("--preprocess", dest="use_preprocess", action="store_true",
                          help="Use robust preprocessing before OCR (default)")
    ocr_mode.add_argument("--fast-ocr", dest="use_preprocess", action="store_false",
                          help="Use one fast Tesseract pass without advanced preprocessing")
    p.set_defaults(use_preprocess=True)
    p.add_argument("--vision", action="store_true",
                   help="Supplement OCR with a configured vision-language model")
    p.add_argument("--vision-detail", action="store_true",
                   help="Analyze overlapping receipt regions with local Ollama (requires --analyze --vision)")
    p.add_argument("--vision-transcribe", action="store_true",
                   help="Print a separate unverified local Ollama transcription (requires --analyze)")
    p.add_argument("--log-level", default="INFO",
                   choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                   help="Console log level (default: INFO)")
    return p


def _configure_logging(level: str) -> logging.Logger:
    """Configure and return a module-level logger."""
    logger = logging.getLogger("receipt_pipeline")
    logger.setLevel(getattr(logging, level))
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
    # Avoid duplicate handlers in repeated runs
    if not logger.handlers:
        logger.addHandler(handler)
    return logger


def main() -> None:
    """Parse arguments and dispatch to library functions in app.main."""
    parser = _build_parser()
    args = parser.parse_args()

    if args.vision_detail and (not args.analyze or not args.vision):
        parser.error("--vision-detail requires --analyze and --vision")
    if args.vision_transcribe and not args.analyze:
        parser.error("--vision-transcribe requires --analyze")
    if args.archive_db and (not args.analyze or not args.confirm_no_pan):
        parser.error("--archive-db requires --analyze and --confirm-no-pan")
    if args.confirm_no_pan and not args.archive_db:
        parser.error("--confirm-no-pan requires --archive-db")
    if args.archive_db and (args.vision or args.vision_transcribe or args.open_url or args.dump_json):
        parser.error("--archive-db cannot be combined with vision, --open-url or --dump-json")
    if args.vision_transcribe:
        try:
            pipeline.require_local_ollama()
        except (ValueError, RuntimeError) as exc:
            parser.error(str(exc))
    image_path = args.image
    if not os.path.exists(image_path):
        parser.error(f"Image not found: {image_path}")

    logger = _configure_logging(args.log_level)

    if args.analyze:
        result = pipeline.analyze_only(
            image_path=image_path,
            use_preprocess=args.use_preprocess,
            use_vision=args.vision,
            use_vision_detail=args.vision_detail,
            use_vision_transcription=args.vision_transcribe,
            print_text=args.print_text,
            print_basket=args.print_basket,
            print_urls=args.print_urls,
            dump_json=args.dump_json,
            open_url=args.open_url,
            logger=logger,
        )
        if args.archive_db:
            try:
                with open(image_path, "rb") as source:
                    original = source.read(MAX_IMAGE_BYTES + 1)
                initialize_archive(args.archive_db)
                receipt_id = create_receipt(args.archive_db, result, [original],
                                            confirmed_no_full_pan=args.confirm_no_pan)
            except (OSError, ValueError, sqlite3.Error) as exc:
                logger.error("Archive failed: %s", redact_sensitive_info(str(exc)))
                sys.exit(1)
            logger.info("Archived receipt ID: %s", receipt_id)
    else:
        # Default to full flow if neither --analyze nor --full specified
        pipeline.full_flow(
            image_path=image_path,
            use_preprocess=args.use_preprocess,
            use_vision=args.vision,
            logger=logger,
        )


if __name__ == "__main__":
    main()
