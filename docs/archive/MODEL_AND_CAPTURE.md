# Model and Capture Setup

> Historical note: This file documents an earlier implementation. Current behavior and recommendations are in [pipeline overview](../PIPELINE_OVERVIEW.md), [OCR troubleshooting](../OCR_TROUBLESHOOTING.md), and [setup guide](../SETUP_AND_CAPTURE.md). Figures and accuracy claims below are not current benchmark results.

## Local Qwen Vision Model

The receipt pipeline keeps Tesseract as the local OCR source and can optionally supplement it with a vision-language model. Robust preprocessing and multi-pass OCR are enabled by default; `--fast-ocr` selects one faster Tesseract pass. A local Ollama endpoint avoids sending receipt images to a hosted service.

1. Install Ollama and pull a vision model:

   ```powershell
   ollama pull qwen2.5vl:3b
   ```

2. Set these environment variables in the process running the app:

   ```powershell
   $env:LLM_BASE_URL = "http://localhost:11434/v1"
   $env:LLM_MODEL = "qwen2.5vl:3b"
   ```

   Ollama uses a placeholder API key automatically when `LLM_BASE_URL` is set and neither `LLM_API_KEY` nor `OPENAI_API_KEY` is present.

3. Run analysis with both OCR preprocessing and vision enabled:

   ```powershell
   python runner.py ".\receipt.jpg" --analyze --vision --print-text --print-basket
   ```

For another OpenAI-compatible provider, configure `LLM_BASE_URL`, `LLM_API_KEY`, and `LLM_MODEL`. Model IDs and free-tier limits change over time. Do not send receipt images to a hosted service unless you are comfortable with that provider's data handling and retention terms.

The `--vision` flag is opt-in. The model receives a downscaled image and OCR text; OCR values win when sources disagree, and the analysis output reports those disagreements. The vision model must not be treated as ground truth. Review totals and transaction identifiers before using them downstream.

## Photo Capture Requirements

There is no camera or upload UI in this repository; the CLI accepts a path to an existing image. Use these capture requirements when adding a mobile or web capture flow:

- Capture the complete receipt, including all four edges, in one image.
- Place it flat on a contrasting, matte surface and keep the camera parallel to the paper.
- Use diffuse lighting; avoid glare, hard shadows, flash reflections, filters, and digital zoom.
- Tap to focus on the printed text and keep the camera steady. Retake visibly blurred or motion-smeared photos.
- Keep the original camera resolution. As a practical acceptance check, the receipt should occupy most of the image and the smallest printed characters should remain legible when zoomed in.
- Accept JPEG and PNG initially. Preserve the original image until extraction is confirmed; do not silently crop away text or QR codes.
- Before upload, show the user the captured image and provide a retake action. Display low-resolution, blur, or incomplete-edge warnings instead of silently accepting a poor capture.

## Data Dictionary and SQL

The current product category dictionary is the `CATEGORIES` list in `app/receipt_parser.py`. Keep the initial normalization dictionary version-controlled and local: add merchant-specific names, aliases, and category mappings only when they are supported by reviewed examples. A database is not required for OCR or semantic extraction.

Add persistence only when the product needs searchable receipt history, multi-device access, or reviewed corrections shared across users. Start with SQLite for a single-user/local application; choose PostgreSQL for a deployed multi-user service. Before storing data, decide consent, retention/deletion, access control, encryption, and whether raw images are needed at all. Receipts can contain transaction IDs, loyalty identifiers, and other personal data.

A minimal future schema would separate `receipts`, `receipt_items`, and reviewed `product_aliases`; keep correction history distinct from model output. Store model name, extraction timestamp, and field-level provenance so OCR, vision, and user-confirmed values remain distinguishable. Do not train or expand a shared dictionary from unreviewed model guesses.

## Current Review Notes

- The non-preprocessed CLI path calls basic Tesseract directly; `--preprocess` opts into the much more expensive multi-variant path.
- OCR candidate selection mostly rewards text length, so longer output is not necessarily more accurate.
- The existing basket parser is regex-based and recognizes a small English category vocabulary.
- The full survey flow catches broad exceptions and falls back to an empty answer set, which can hide LLM or browser failures.
- Existing `tests/` files are executable scripts rather than collected automated tests. Add a labeled receipt fixture set and measure field-level precision/recall before tuning OCR or model prompts.