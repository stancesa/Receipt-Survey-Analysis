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
