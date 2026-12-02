# Receipt Analyzer

A Python CLI pipeline for reading receipt images, extracting receipt and basket data, finding likely survey URLs, and optionally using a vision-language model or Playwright survey workflow.

## Quick Start

Install Python dependencies and Tesseract OCR. On Windows, make sure the Tesseract executable is available on `PATH`.

```powershell
python -m pip install -r requirements.txt
python runner.py ".\path\to\receipt.jpg" --analyze --print-text --print-basket --print-urls
```

Robust preprocessing and multi-pass OCR are enabled by default. Use `--fast-ocr` for a faster, single-pass path. Add `--vision` to supplement OCR with the configured vision-language model. See [model and capture setup](docs/SETUP_AND_CAPTURE.md) before sending images to any hosted endpoint.

For difficult long receipts, `--analyze --vision --vision-detail` additionally
examines overlapping image sections using local Ollama. This opt-in mode can be
slow and resource-intensive. Its item groups and survey URL candidates are
unverified; conflicting item groups remain separate and its URLs are never
automatically selected or opened. Always compare them with the original.

`--print-text` always prints Tesseract OCR. For an additional, unverified local
vision transcription of one photo, use `--vision-transcribe` after configuring
local Ollama; it is displayed separately and never used to select URLs or
structured fields. For the reviewed Fortinos photo, see the commands in
[model setup](docs/SETUP_AND_CAPTURE.md). This is slow and memory-intensive,
and results vary. To compare text quality against a reviewed transcription,
use `--runner-analysis --runner-text --vision-transcribe` as described in the
[benchmark guide](benchmarks/README.md).

The default OCR path is an intake ensemble: it assesses blur, resolution, shadows, exposure, and contrast; produces original, shadow-recovered, rectified, and binary variants; then chooses the OCR result using word confidence and receipt signals. It prints a review recommendation when the capture or OCR result is unreliable.

The JSON `basket` contains item names, recognized prices, and approximate keyword-based categories; quantities currently default to 1 rather than being extracted. OCR can miss or misread items and prices, especially in distant photos. An empty basket means no items were recognized, not that nothing was purchased: photograph the itemized part closely and review the result. `--vision` can help when configured, but its results also need review.

Survey URL ranking considers printed addresses and nearby survey language as well as QR codes. Generic links remain candidates but are not automatically chosen without survey hints. Rankings do not verify a website or repair OCR errors; inspect the address before opening it. The analyzer does not automatically visit extracted URLs.

Analysis also reports explicitly labeled store, location, receipt, transaction,
terminal, register, survey and invitation identifier candidates in
`identifier_candidates`. Check every
candidate against the original receipt: OCR can misread digits, and a label
does not prove a survey will accept that value. Long numeric codes may resemble
payment-card numbers and be redacted; a withheld value must be entered manually
from the receipt. Unlabeled or unreadable identifiers are not inferred. Vision
transaction IDs are not used unless they match a labeled OCR candidate.

The full survey workflow also requires a configured LLM and `data/user_profile.json`. Review its generated answers and browser behavior before relying on survey submission.

## Local receipt archive (experimental)

SQLite stores an analysis JSON object with its original PNG/JPEG bytes locally,
without a database server. Archiving is opt-in. Before archiving, inspect the
original image and confirm it contains **no full card number**; OCR cannot
guarantee that. The archive rejects PAN-like strings in JSON, but detection is
fallible. Other personal information may still be present.

Choose a private, access-controlled local folder outside cloud-synchronized
directories. SQLite does not encrypt this database; use an encrypted volume
where appropriate. The following creates a directory under local app data:

```powershell
New-Item -ItemType Directory -Force "$env:LOCALAPPDATA\ReceiptAnalyzer"
python runner.py ".\path\to\receipt.jpg" --analyze --archive-db "$env:LOCALAPPDATA\ReceiptAnalyzer\receipts.sqlite3" --confirm-no-pan
```

The command prints the receipt ID. `--confirm-no-pan` is your confirmation,
not automatic image verification. The CLI currently archives one image per
receipt. To keep archive runs local and prevent a separate unchecked JSON
write, `--archive-db` cannot be combined with `--vision`, `--open-url`, or
`--dump-json`. The Python API can store multiple ordered originals under one ID:

```python
from app.receipt_archive import create_receipt, delete_receipt, get_receipt, initialize_archive

initialize_archive(database_path)
receipt_id = create_receipt(database_path, analysis_json, original_image_bytes,
                            confirmed_no_full_pan=True)
result, originals = get_receipt(database_path, receipt_id)
# When no longer needed:
delete_receipt(database_path, receipt_id)
```

`original_image_bytes` is a list of PNG/JPEG byte strings. Originals are stored
unchanged and keyed by SHA-256; duplicates share storage and retrieval checks
their hashes. Long-receipt stitching is not implemented. Originals and JSON
are kept until explicitly deleted. SQLite secure deletion is enabled, but
backups, journals, filesystem snapshots and storage hardware can retain
copies; manage those separately. The archive has no encryption, review UI,
automatic retention, or completed migration framework yet.

## Local knowledge base

`app.knowledge_base` provides a private SQLite foundation for user-confirmed merchant aliases, OCR corrections, and survey facts. It is queried by the local LLM before it answers survey questions, but receipt images and raw OCR text are never saved automatically. The default database is `data/receipt_knowledge.sqlite3` and is excluded from Git.

Add only facts you have reviewed, for example:

```python
from app.knowledge_base import add_merchant_rule, add_survey_fact

add_merchant_rule("Fortinos", "PCO", "PC Optimum", "Loyalty-program label")
add_survey_fact("Fortinos", "parking", "The lot is underground",)
```

## Experimental structured OCR foundation

Phase 2 provides an independent local OCR entry point; it does not yet extract
merchant fields, items, or totals. Its response is always marked for review.
It is not a production-ready replacement for the survey workflow.

```powershell
python -m pip install -r requirements.txt
python -m pip install -r requirements-ocr-extra.txt
python -c "import easyocr; easyocr.Reader(['en'], gpu=False, download_enabled=True, verbose=False)"
python receipt_ocr_cli.py ".\path\to\receipt.jpg" --engines ensemble
```

The explicit EasyOCR setup command downloads English weights once. Processing
uses local weights only and does not download models. Tesseract must be
installed separately and available on `PATH`. Optional PDF and HEIC input uses
PyMuPDF and pillow-heif from the extra requirements. `--orientation`,
`--deskew`, `--rectify`, and `--detect-receipts` enable experimental geometric
steps; none is enabled by default. Segmentation can miss or crop receipts and
dewarping is not yet available. Output OCR text is redacted, but OCR-based redaction is fallible;
do not treat original images or results as safe for public sharing.

See the [labeling instructions](benchmarks/README.md) and
[interim benchmark](docs/PHASE2_BENCHMARK.md). Confidence is uncalibrated;
the Pydantic response serializes decimal monetary values as JSON strings.

## Documentation

- [Technology stack and project layout](docs/TECH_STACK.md)
- [Documentation index](docs/README.md)
- [Pipeline overview, file map, benefits, and limitations](docs/PIPELINE_OVERVIEW.md)
- [Model, photo capture, privacy, and SQL guidance](docs/SETUP_AND_CAPTURE.md)
- [OCR troubleshooting and evaluation](docs/OCR_TROUBLESHOOTING.md)
- [Fortinos receipt benchmark and OCR iteration results](docs/OCR_BENCHMARK.md)
- [Historical OCR and cropping notes](docs/archive/README.md)
