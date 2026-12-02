# Pipeline Overview

This document describes the current implementation, not an intended or guaranteed accuracy level. The main entry points are `runner.py` for the CLI and `main.py` for orchestration.

The separate `python -m app.receipt_lab` evaluation command runs local OCR adapters
and optional paper isolation or UVDoc correction. See the
[technical stack](TECHNICAL_STACK.md) for the implemented recognition flow,
accuracy methodology, engine alternatives and missing learning components, and
the [receipt OCR review](RECEIPT_OCR_REVIEW.md) for package installation details.

## End-to-End Flow

```text
Image path
  -> runner.py
  -> main.py: OCR, QR/metadata extraction, basket parsing
  -> optional receipt_vision.py: image + OCR semantic extraction
  -> analyze-only JSON/summary, or URL ranking and survey flow
  -> browser.py: detect questions, request LLM answers, fill and submit
```

The OCR/preprocessing path is selected by default. `--fast-ocr` opts out of advanced preprocessing and multi-pass OCR. Vision analysis is opt-in with `--vision`.

## Components

### CLI and dispatch

Files: [runner.py](../runner.py)

Benefit: Validates the input path and exposes analyze/full modes, OCR mode, vision, and output options.

Limitation: Accepts a file path only; there is no camera capture or upload UI.

### Orchestration

Files: [main.py](../main.py)

Benefit: Centralizes analyze-only and full survey flows, and combines QR candidates with text-extracted URLs.

Limitation: Vision errors are logged and OCR continues, so callers should inspect recognition warnings. The receipt lab saves per-run image variants for evaluation.

### Image preprocessing

Files: [app/preprocess.py](../app/preprocess.py)

Benefit: Corrects contrast, illumination, small skew, likely perspective, and image scale; exposes intermediate images and QR candidates.

Limitation: Geometry and crop checks are heuristic. Poor crops, strong perspective, blur, glare, tiny print, or unusual layouts can still cause failures.

### OCR

Files: [app/ocr.py](../app/ocr.py), [app/ocr_strong.py](../app/ocr_strong.py)

Benefit: Tesseract provides local text extraction; the robust path tries rotations, threshold variants, page segmentation modes, and image tiles.

Limitation: Multi-pass work is slower. Candidate scoring rewards text coverage and receipt-like tokens rather than measured character accuracy. Low confidence triggers a review recommendation rather than rejecting output.

### QR, metadata, and URLs

Files: [app/ocr.py](../app/ocr.py), [app/preprocess.py](../app/preprocess.py), [app/link_finder.py](../app/link_finder.py)

Benefit: QR decoding can recover survey links that OCR misses; regexes extract likely merchant, date, transaction ID, and total; URL scoring ranks candidates.

Limitation: Regexes and URL keyword/context scores are heuristic. Links can be missed or misranked, and a positive score does not prove a URL is safe or is a survey. Generic QR links without survey hints are shown as candidates but are not automatically selected.

### Receipt parsing

Files: [app/receipt_parser.py](../app/receipt_parser.py), [app/schema.py](../app/schema.py)

Benefit: Converts recognized lines into typed basket items and assigns a basic category.

Limitation: Regex parsing is format-sensitive and requires a legible two-decimal price; quantity defaults to `1`; category vocabulary is small and English-only; discounts, tax lines, weights, and ambiguous prices are not reconciled against totals. An empty basket means no items were recognized, not that no purchases were made.

### Vision-language extraction

Files: [app/receipt_vision.py](../app/receipt_vision.py), [app/llm_client.py](../app/llm_client.py)

Benefit: Optional Qwen or another OpenAI-compatible vision model can inspect the image and OCR text together, fill missing scalar fields, and report disagreements.

Limitation: Model output can be wrong or incomplete. Nonempty vision values and basket replace OCR results, with warnings on disagreement. The image is sent unredacted to the configured endpoint; local Ollama avoids a hosted provider but not local retention.

### Survey answer generation

Files: [app/ai_agent.py](../app/ai_agent.py), [app/llm_client.py](../app/llm_client.py)

Benefit: Uses receipt context, profile, detected questions, and answer options to produce structured answers through a configurable model.

Limitation: Requires a valid profile file and compatible model endpoint. Answers are generated guesses, not verified statements about the user's experience. No answer-quality validation is performed.

### Browser automation

Files: [app/browser.py](../app/browser.py)

Benefit: Playwright can detect common form controls, fill supported inputs, and submit a survey.

Limitation: Selectors are generic and best-effort; labels and matrix layouts vary. Exceptions while filling are swallowed, and submission is attempted without a user confirmation gate. Do not rely on it for unattended submission.

### Shared types and utilities

Files: [app/schema.py](../app/schema.py), [app/utils.py](../app/utils.py), `utils/`

Benefit: Dataclasses keep receipt/question data consistent; helper modules provide image/file checks, logging, timing, and sensitive-text patterns.

Limitation: `utils/ocr_utils.py` is a separate, currently broken Tesseract helper, not the primary OCR path. Basic and robust legacy OCR text are redacted; images sent to vision are not. The receipt lab deliberately preserves unredacted evidence for local evaluation.

### Tests and fixtures

Files: `tests/`

Benefit: Contains small examples for Tesseract, QR decoding, and URL ranking.

Limitation: The collected tests cover preprocessing, vision merge, OCR adapters, failures and transcript metrics. There is still no human-labeled receipt corpus or field-level accuracy benchmark; mocked adapter tests do not establish model quality.

## Module Directory

```text
runner.py                 CLI arguments and dispatch
main.py                   Pipeline orchestration
app/
  receipt_lab.py          Independent OCR comparison and local evidence reports
  ocr_engines.py          Tesseract/Paddle/GLM/OpenOCR/PARSeq adapters and UVDoc
  receipt_image.py        Optional paper isolation with source crop metadata
  ocr_evaluation.py       Reference-based transcript error and accuracy metrics
  preprocess.py           Image normalization, crop/warp, QR candidates
  ocr.py                  Tesseract entry points, regex metadata, QR decoding
  ocr_strong.py           Multi-variant OCR search and candidate scoring
  receipt_parser.py       Basket-line parsing and fixed category dictionary
  receipt_vision.py       Optional multimodal receipt extraction and merge
  llm_client.py           Shared OpenAI-compatible client configuration
  link_finder.py          Heuristic survey URL ranking
  ai_agent.py             LLM survey-answer generation
  browser.py              Playwright question detection and form interaction
  schema.py               Receipt, basket, question, and answer dataclasses
  utils.py                Profile loading and sensitive-text redaction
utils/                    Supporting image, file, OCR, logging, and timing helpers
tests/                    Regression tests and sample images
docs/                     Active setup, architecture, and troubleshooting docs
```

## Improvement Priorities

1. Build a consented, labeled set of varied receipts and measure exact field/item accuracy before changing OCR scoring.
2. Add confidence/provenance per field and route disagreements or low-confidence results to human review.
3. Ensure redaction and retention behavior is explicit before images or extracted data reach any model endpoint.
4. Add camera/upload capture only when a user-facing interface is in scope; validate blur, crop completeness, and resolution before accepting a photo.
5. Add SQL only when receipt history, shared corrections, or multi-user access is required. Keep model predictions separate from reviewed corrections.
