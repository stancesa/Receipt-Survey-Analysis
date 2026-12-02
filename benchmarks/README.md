# Receipt evaluation labels

Copy `label_template.json` into the ignored `benchmarks/local/` directory and
set `image` to a path relative to the label. Keep private images and labels out
of Git. Labels may contain sensitive receipt text; redact PAN-like numbers
before saving them. The program redacts both OCR text and truth before scoring,
but automatic redaction cannot guarantee removal of every sensitive value.

Set `ocr_text` to a reviewed transcription, or leave it null if unlabelled.
`fields` contains only reviewed fields, for example
`{"merchant_name": "Example", "total": "12.34"}`; use null for a reviewed
absent field. Omit unreviewed fields. To evaluate items, add an `items` array of
objects with `description` and decimal-string `amount`; omit it if unlabelled.
Set `needs_review` only when a human has assigned the review label.
`source_locations` maps field names to arrays of quads, each containing four
`{"x": ..., "y": ...}` points in encoded original-image pixel coordinates.
PDF labels use pixels of the page rendered at 200 DPI. The current benchmark
scores a label only when the file produces one page/receipt.

Run from the repository root:

```powershell
python benchmark_receipts.py --labels benchmarks\local\example.json --output benchmarks\local\report.md
```

For latency without labeled data, pass `--images` followed by image paths.
Add `--geometry-ablations` to compare perspective, cardinal orientation and
deskew separately against the enhanced Tesseract baseline. Per-operation
illumination, denoising and dewarp ablations are not yet available.
Reports contain aggregate metrics only; keep them local if they could reveal
information through sample counts or filenames chosen as output paths.

## Benchmark the existing analysis CLI

The separate `--runner-analysis` mode measures the legacy `runner.py` analysis
path rather than the experimental OCR-only pipeline. It accepts reviewed
transcription JSON files with `schema_version`, `image` and `fields`, such as
those under the ignored `benchmarks/transcribed receipts/` directory. Image
paths are relative to the repository root when run from there; use
`--image-root` to select another base.

```powershell
python benchmark_receipts.py --runner-analysis --labels "benchmarks\transcribed receipts\R1 - Fortinos_October 18, 2025.json"
```

This mode scores non-null merchant name, printed or ISO date, total, survey URL
and labeled store, receipt, transaction, register and terminal IDs. It scores
each `fields.items` entry by its reviewed `printed_name` and `line_total`,
including duplicates. Null fields and `[REDACTED]` identifiers are unscored,
not treated as absent; unrecognized fields, source-location descriptions and
the transcription are not scored by default. A missing `items` array is unscored; use an
empty array only when no items is a reviewed fact.

Add `--runner-text` to score the runner's redacted Tesseract text against a
reviewed `ocr_text` using normalized character and word error rates. The
report contains aggregate scores, not receipt text. Vision supplements
structured fields; it does not change the Tesseract transcription.

```powershell
python benchmark_receipts.py --runner-analysis --runner-text --labels "benchmarks\transcribed receipts\R1 - Fortinos_October 18, 2025.json"
```

With local Ollama configured, add `--vision-transcribe` to score its separate
unverified transcription against the same reviewed text. A failed
transcription fails the benchmark; neither the reference nor the prediction
is printed in the report.

Add `--vision` to compare OCR plus vision, after setting `LLM_BASE_URL` to
local Ollama on port 11434 and `LLM_MODEL` to an installed vision model.
Vision failures fail the benchmark rather than silently reporting an OCR-only
result. Structured-field scores alone do not establish OCR text accuracy, and
one receipt cannot establish general accuracy. Review any resulting URLs and
identifiers before using them.

Add `--vision-detail` alongside `--vision` to evaluate overlapping local vision
tiles. The `survey_url_in_vision_candidates` metric only checks whether the
correct URL appears among the unverified candidates; it does not measure extra
incorrect candidates or treat a candidate as the automatically selected URL.
The report counts receipts with incomplete tile responses separately.

The local adapters accept SROIE's eight-coordinate text lines plus entity JSON,
or CORD JSON containing `valid_line` and `gt_parse`. For example:

```powershell
python -m app.dataset_adapters sroie --image receipt.jpg --boxes path\to\box.txt --annotation path\to\entities.json --output benchmarks\local\receipt.json
python -m app.dataset_adapters cord --image receipt.png --annotation path\to\cord.json --output benchmarks\local\cord.json
```

SROIE dates are interpreted as day-first. CORD menu descriptions and prices
and its total price are mapped when present; other fields and field-level
boxes are not inferred. Ambiguous money or date formats fail explicitly.
Verify adapter output against the dataset version and review its licensing and
privacy terms; datasets are not included or downloaded by this project.
