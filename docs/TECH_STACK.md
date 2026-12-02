# Technology Stack and Layout

This describes the checked-in implementation and declared dependencies, not a
claim that every listed package is used or that deployment is production-ready.

## Runtime and dependencies

| Technology | Role |
| --- | --- |
| Python | CLI, orchestration, parsing, evaluation, and standard-library `unittest`, `sqlite3`, JSON, and HTTP-related utilities. |
| Tesseract and `pytesseract` | Local OCR for both receipt paths. Tesseract is a separate native installation. |
| OpenCV (`opencv-python-headless`), NumPy, Pillow | Image loading, preprocessing, geometry, segmentation, and QR decoding. |
| `pyzbar` and native ZBar | Optional QR decoder fallback when installed; neither is in the requirements files. |
| OpenAI Python SDK | OpenAI-compatible client for optional vision extraction and survey answers. Endpoints can be local or hosted. |
| Ollama | Optional local model server. Detailed vision requires localhost on port 11434. `qwen2.5vl:3b` and `gemma4:26b` are example models, not Python dependencies. |
| Playwright | Optional browser interaction for the full survey workflow; its browser binaries require separate installation. |
| SQLite | Standard-library local knowledge base and opt-in receipt archive; FTS5 supports knowledge searches. |
| Pydantic v2, `pycountry` | Experimental structured receipt schema and country/currency validation. |
| `qrcode` | QR generation in tests. |
| EasyOCR | Optional local alternative OCR engine from `requirements-ocr-extra.txt`; model weights must be provisioned separately. |
| PyMuPDF, pillow-heif | Optional PDF and HEIC input for the experimental OCR path. |
| FastAPI, Uvicorn, `python-multipart`, LangChain, `python-dotenv` | Declared in `requirements.txt`, but no active application imports were found. There is no implemented HTTP API. The CLI does not automatically load `.env`. |

Dependency ranges and exact names are in [requirements.txt](../requirements.txt)
and [requirements-ocr-extra.txt](../requirements-ocr-extra.txt); most runtime
packages are not pinned. The [Dockerfile](../Dockerfile) and
[docker-compose.yml](../docker-compose.yml) are present, but the current
Dockerfile does not copy the root `main.py` it runs and should not be treated as
a working deployment. The dev container configuration is separate.

## Project layout

```text
runner.py                 Analysis and survey CLI
main.py                   Main pipeline orchestration
receipt_ocr_cli.py        Separate experimental OCR-only CLI
benchmark_receipts.py     Local evaluation and aggregate reporting
app/                      OCR, vision, parsing, browser, schemas, storage
utils/                    Supporting helpers
tests/                    Tests, synthetic fixtures, sample receipt images
benchmarks/               Label template, benchmark guide, private local labels
examples/legacy-output/   Retained historical outputs; not ground truth
docs/                     Current guides and historical documentation
receipt-survey-agent/     Historical survey-template placeholder
```

`.venv`, `.env`, the local database, and private benchmark annotations are
local working data, not artifacts to publish. Existing sample receipts and
historical outputs may also contain sensitive information. Review before
sharing; regex redaction is fallible, and original images sent to vision are
not redacted.

## Execution and validation

The default `runner.py --analyze` path is Tesseract-based. `--vision` opts into
an image model for structured fields; `--vision-detail` adds local overlapping
tiles and review-only URL candidates. Neither changes `--print-text`. The
optional `--vision-transcribe` mode produces a separate model transcription.
The separate OCR CLI and optional EasyOCR engine are experimental. See
[setup](SETUP_AND_CAPTURE.md), [pipeline overview](PIPELINE_OVERVIEW.md), and
the [benchmark guide](../benchmarks/README.md).

Run the collected regression suite from the repository root:

```powershell
python -m unittest discover -s tests
```
