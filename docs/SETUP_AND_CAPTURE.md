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

Vision is opt-in. For Ollama on port 11434, the app attempts to focus on the
receipt boundary and limits the image to 1200 pixels on its longest side and
the OCR hint to 3000 characters to fit typical local context windows. Boundary
detection can omit content, and these limits do not guarantee that every
request fits. Other endpoints receive a downscaled full image and up to 12000
OCR characters. When vision returns a scalar field or basket, that result
takes precedence except for transaction IDs, which require a matching,
explicitly labeled OCR value. OCR fills fields vision leaves unknown and
supplies the basket if vision returns none. Disagreements are reported in
`recognition_warnings`. The model may still invent or misread values; verify
all results against the original image, including product names. Image bytes
are not redacted before the vision request.

For long receipts, the optional detailed mode reads overlapping receipt
sections separately. It requires `--analyze --vision --vision-detail` and an
Ollama endpoint on localhost port 11434; it refuses hosted endpoints before
processing. Set `LLM_MODEL` to an installed vision-capable model. For example:

```powershell
$env:LLM_BASE_URL = "http://127.0.0.1:11434/v1"
$env:LLM_MODEL = "gemma4:26b"
python runner.py ".\receipt.jpg" --analyze --vision --vision-detail --print-basket --print-urls
```

The 26B model needs substantial RAM and/or GPU memory and can affect other
users of the computer. On the reviewed Fortinos image it recovered both reviewed
item lines and the survey URL as a candidate. `--print-text` still shows
Tesseract output. This single example
does not establish general accuracy. Processing runs once per tile and can be slow; images
requiring more than 12 tiles are rejected by detailed vision. Receipt boundary
detection can omit content, and incomplete model responses are reported.
The basket is replaced only if all nonempty tile item groups agree; conflicting
groups are retained separately in the JSON and printed for review. Quantities
still default to one. Model-reported URLs appear separately as unverified
`vision_url_candidates`; they are not ranked, automatically selected, or opened
by `--open-url`. A partial or false URL may still be suggested, so check the
printed address. Identifiers are not extracted by detailed vision.

## Local vision transcription

The separate `--vision-transcribe` option transcribes non-overlapping sections
of a single photo using a local Ollama model. For the reviewed photo, the
installed `qwen2.5vl:3b` produced fewer transcription errors than Tesseract;
this is not evidence of accuracy on other receipts.

```powershell
$env:LLM_BASE_URL = "http://127.0.0.1:11434/v1"
$env:LLM_MODEL = "qwen2.5vl:3b"
python runner.py ".\receipt.jpg" --analyze --vision-transcribe --print-text --print-basket --print-urls
```

The additional section is a model-generated transcription, **not verified
OCR**: it can omit, invent or change text, and receipt cropping and tile
boundaries can omit lines. Compare it with the original. It is not used to
populate fields or select/open URLs. `--print-text` remains the separate
Tesseract result. A requested `--dump-json` includes the redacted transcription;
regex redaction is fallible and original images are sent unredacted to local
Ollama. Long numbers may be withheld.

This mode requires localhost port 11434, does not use proxies or follow
redirects, and uses CPU inference (up to four threads). It can take several
minutes and significant memory; allow other users of a shared computer to
continue working. It rejects images requiring more than 12 tiles and reports
timeouts, invalid responses, and truncated output instead of silently treating
them as successful. It cannot be combined with `--archive-db`.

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