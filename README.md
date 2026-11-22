# Receipt Analyzer

A Python CLI pipeline for reading receipt images, extracting receipt and basket data, finding likely survey URLs, and optionally using a vision-language model or Playwright survey workflow.

## Quick Start

Install Python dependencies and Tesseract OCR. On Windows, make sure the Tesseract executable is available on `PATH`.

```powershell
python -m pip install -r requirements.txt
python runner.py ".\path\to\receipt.jpg" --analyze --print-text --print-basket --print-urls
```

Robust preprocessing and multi-pass OCR are enabled by default. Use `--fast-ocr` for a faster, single-pass path. Add `--vision` to supplement OCR with the configured vision-language model. See [model and capture setup](docs/SETUP_AND_CAPTURE.md) before sending images to any hosted endpoint.

The default OCR path is an intake ensemble: it assesses blur, resolution, shadows, exposure, and contrast; produces original, shadow-recovered, rectified, and binary variants; then chooses the OCR result using word confidence and receipt signals. It prints a review recommendation when the capture or OCR result is unreliable.

The full survey workflow also requires a configured LLM and `data/user_profile.json`. Review its generated answers and browser behavior before relying on survey submission.

## Local knowledge base

`app.knowledge_base` provides a private SQLite foundation for user-confirmed merchant aliases, OCR corrections, and survey facts. It is queried by the local LLM before it answers survey questions, but receipt images and raw OCR text are never saved automatically. The default database is `data/receipt_knowledge.sqlite3` and is excluded from Git.

Add only facts you have reviewed, for example:

```python
from app.knowledge_base import add_merchant_rule, add_survey_fact

add_merchant_rule("Fortinos", "PCO", "PC Optimum", "Loyalty-program label")
add_survey_fact("Fortinos", "parking", "The lot is underground",)
```

## Documentation

- [Documentation index](docs/README.md)
- [Pipeline overview, file map, benefits, and limitations](docs/PIPELINE_OVERVIEW.md)
- [Model, photo capture, privacy, and SQL guidance](docs/SETUP_AND_CAPTURE.md)
- [OCR troubleshooting and evaluation](docs/OCR_TROUBLESHOOTING.md)
- [Fortinos receipt benchmark and OCR iteration results](docs/OCR_BENCHMARK.md)
- [Historical OCR and cropping notes](docs/archive/README.md)
