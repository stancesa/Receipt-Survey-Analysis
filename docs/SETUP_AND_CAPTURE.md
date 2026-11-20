# Model and Capture Setup

## Local Qwen Vision Model

Tesseract remains the local OCR engine. The optional vision-language step can inspect the receipt image alongside OCR text. A local Ollama endpoint keeps the image on the local machine, subject to your Ollama configuration and local storage practices.

1. Install Ollama and pull a vision model:

   ```powershell
   ollama pull qwen2.5vl:3b
   ```

2. Set the endpoint and model for the app process:

   ```powershell
   $env:LLM_BASE_URL = "http://localhost:11434/v1"
   $env:LLM_MODEL = "qwen2.5vl:3b"
   ```

   With a custom `LLM_BASE_URL`, the client uses a placeholder key if neither `LLM_API_KEY` nor `OPENAI_API_KEY` is set.

3. Run analysis with vision enabled:

   ```powershell
   python runner.py ".\receipt.jpg" --analyze --vision --print-text --print-basket
   ```

For another OpenAI-compatible provider, configure `LLM_BASE_URL`, `LLM_API_KEY`, and `LLM_MODEL`. Model IDs and free-tier terms change. The same `LLM_MODEL` setting is used by receipt vision and survey-answer generation. Do not send images to a hosted endpoint unless its handling and retention terms are acceptable.

Vision is opt-in. The model receives a downscaled image and OCR text. When vision returns a scalar field or basket, that result takes precedence; OCR fills fields vision leaves unknown and supplies the basket if vision returns none. Disagreements are reported in `recognition_warnings`. The model may still be wrong, so verify important fields. Image bytes are not redacted before the vision request.

## Photo Capture Requirements

This repository currently accepts a local image path; it does not implement a camera or upload UI. Use these as acceptance requirements if a capture interface is added:

- Include the entire receipt and all edges in one frame.
- Place it flat on a contrasting, matte surface; hold the camera parallel to the paper.
- Use diffuse lighting and avoid glare, hard shadows, filters, flash reflections, and digital zoom.
- Focus on the smallest printed text and keep the camera steady. Retake visibly blurred or motion-smeared photos.
- Preserve original camera resolution and show a preview with a retake option. Warn on blur, low resolution, or missing edges rather than silently accepting a poor image.
- Start with JPEG and PNG support. Do not silently crop away text or QR codes.

## Data Dictionary and SQL

The current category dictionary is `CATEGORIES` in `app/receipt_parser.py`. Keep aliases and categories version-controlled and based on reviewed examples. SQL is not required for extraction.

Add persistence when the product requires searchable receipt history, multi-device access, or shared reviewed corrections. SQLite fits a single-user local app; PostgreSQL fits a deployed multi-user service. Before storing anything, set consent, retention/deletion, access-control, and encryption policies. Decide whether raw images are needed: receipts may include transaction, payment, or loyalty identifiers.

A future schema can separate `receipts`, `receipt_items`, reviewed `product_aliases`, and correction history. Store provenance (OCR, model, or user-confirmed), model/version, and extraction time separately. Do not add unreviewed model guesses to a shared dictionary.