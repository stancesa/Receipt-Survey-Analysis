# Receipt Analyzer

A Python CLI pipeline for reading receipt images, extracting receipt and basket data, finding likely survey URLs, and optionally using a vision-language model or Playwright survey workflow.

## Quick Start

Install Python dependencies and Tesseract OCR. On Windows, make sure the Tesseract executable is available on `PATH`.

```powershell
python -m pip install -r requirements.txt
python runner.py ".\path\to\receipt.jpg" --analyze --print-text --print-basket --print-urls
```

Robust preprocessing and multi-pass OCR are enabled by default. Use `--fast-ocr` for a faster, single-pass path. Add `--vision` to supplement OCR with the configured vision-language model. See [model and capture setup](docs/SETUP_AND_CAPTURE.md) before sending images to any hosted endpoint.

The full survey workflow also requires a configured LLM and `data/user_profile.json`. Review its generated answers and browser behavior before relying on survey submission.

## Documentation

- [Documentation index](docs/README.md)
- [Pipeline overview, file map, benefits, and limitations](docs/PIPELINE_OVERVIEW.md)
- [Model, photo capture, privacy, and SQL guidance](docs/SETUP_AND_CAPTURE.md)
- [OCR troubleshooting and evaluation](docs/OCR_TROUBLESHOOTING.md)
- [Historical OCR and cropping notes](docs/archive/README.md)
