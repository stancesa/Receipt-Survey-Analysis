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

## Independent OCR comparison

The optional receipt lab supports PaddleOCR with UVDoc correction, GLM-OCR through
Transformers, OpenOCR, and PARSeq through docTR. It retains each engine's evidence
and compares original/corrected images without entering the survey workflow.
Use Python 3.11+ and a separate environment for each engine profile; see the
[installation and evaluation guide](docs/RECEIPT_OCR_REVIEW.md#running-the-comparison).

```sh
python -m pip install -r requirements/ocr-paddle.txt
python -m app.receipt_lab receipt.jpg --engines tesseract paddle --correction uvdoc
```

DocRes is deferred because a suitable pip package was not verified. Fusion and
learning from reviewed corrections are roadmap work, not implemented training.

For long receipts, `--engines glm-receipt --correction paper` isolates the sheet
and adds a bottom-section recognition pass. See the [Fortinos evaluation](docs/FORTINOS_OCR_EVALUATION.md)
for measured accuracy, remaining errors and installation instructions. This option
is available in the comparison CLI; it does not change the survey runner.

## Documentation

- [Technical stack, accuracy methodology, alternatives and missing components](docs/TECHNICAL_STACK.md)
- [External project comparison and receipt-system design proposal](docs/RECEIPT_DESIGN_REVIEW.md)
- [Receipt OCR review, package decisions, and learning roadmap](docs/RECEIPT_OCR_REVIEW.md)
- [Fortinos receipt evaluation and reproduction](docs/FORTINOS_OCR_EVALUATION.md)

- [Documentation index](docs/README.md)
- [Pipeline overview, file map, benefits, and limitations](docs/PIPELINE_OVERVIEW.md)
- [Model, photo capture, privacy, and SQL guidance](docs/SETUP_AND_CAPTURE.md)
- [OCR troubleshooting and evaluation](docs/OCR_TROUBLESHOOTING.md)
- [Fortinos receipt benchmark and OCR iteration results](docs/OCR_BENCHMARK.md)
- [Historical OCR and cropping notes](docs/archive/README.md)
