# Fortinos receipt OCR evaluation

This is a development evaluation of `tests/sample images/Fortinos_October 18, 2025.jpg`.
It is not a held-out benchmark or evidence of accuracy across other receipts.
The [technical stack guide](TECHNICAL_STACK.md) explains the complete recognition
flow, alternative engines, annotation limits and missing evaluation/fusion stages.

## Reference and metric

The reference was visually transcribed from enlarged regions of the original photo
before the new recognition experiments were scored. It is **provisional and
assistant-transcribed**, not independently human-verified. The source is blurred;
phone/street digits, product identifiers/tax flags, masked-card characters and
small payment identifiers remain ambiguous. Those lines are retained in the
reference, rather than removed to improve the score.

Local reference: `receipt_data/transcripts/fortinos-2025-10-18.reference.txt`.
Its accompanying JSON records the scope, uncertainties and expected key values.
The reference SHA-256 is
`6941a0cb91d8be1f071afc244655d2e1ab44561b601cf6d2f554a9cb56194ed6`.
After Unicode NFC and whitespace normalization, it contains 1,300 characters and
206 words. Case, punctuation and digits remain significant. The reference omits
the unreadable logo slogan, decorative separator rows, QR/barcode graphics and
repeated `pts` artwork; printed barcode digits and the main Optimum text are
included. Any extra text an engine emits still counts as insertions in the score.

Character accuracy is `max(0, 1 - character_error_rate)`. The target is strictly
more than 90% character accuracy. Word accuracy is also reported separately using
word edit distance; it is not interchangeable with character accuracy. A numerical
transcription score does not prove that every financial field is correct.

The reference is used only for evaluation. It is never supplied to an OCR model,
used as a prompt, or copied into a prediction. No store-specific spelling or
number corrections are applied to the model output.

This score is neither agreement between engines nor an OCR confidence value. The
same receipt was used to choose the strategy, and reference errors can move the
score in either direction. Long promotional text receives the same per-character
weight as item prices. The local key-text checks do not measure general field/item
accuracy, and the scorer does not yet support unreadable-region masks or corpus
evaluation. Independent human review and held-out receipts are needed before
treating this as an acceptance benchmark.

## Experiments

| Experiment | Character accuracy |
| --- | ---: |
| Existing Tesseract, full photo | 21.00% |
| Existing Tesseract, UVDoc on full photo | 30.54% |
| Existing PaddleOCR mobile, full photo | 67.38% |
| Existing PaddleOCR mobile, UVDoc on full photo | 66.15% |
| Paper isolation + mobile Paddle + geometric row grouping (experimental) | 69.00% |
| Paper isolation + Paddle server recognizer + row grouping (experimental) | 55.46% |
| Paper isolation + grayscale/contrast Tesseract, best tested | 52.15% |
| Paper isolation + Wiener deblurring + Tesseract, best tested | 50.77% |
| Paper isolation + UVDoc + Tesseract | 53.92% |
| GLM-OCR, full original photo | 85.08% |
| Paper isolation + GLM-OCR, single full-receipt pass | 87.15% |
| Paper isolation + GLM-OCR, three overlapping sections (experimental) | 89.62% |
| Paper isolation + GLM-OCR, full receipt plus final experimental section | 91.38% |
| Paper isolation + GLM-OCR, full receipt plus standard bottom 800 pixels | **90.85%** |

These trials do not justify replacing the mobile Paddle recognizer with its server
counterpart or enabling deblurring by default. The original baseline also includes
background/carpet detections and incorrect text-line orientation decisions.

The reusable `glm-receipt` strategy uses the standard bottom crop. Its measured
output has **119 character edits / 1,300 characters (90.85% character accuracy)**
and **21 word edits / 206 words (89.81% word accuracy)**. This clears the chosen
character threshold, but does not meet a 90% word-accuracy threshold. The
experimental section boundary scored higher; it is retained in the experiment
record, not embedded as coordinates for this particular photo.

The final transcript recovers both item prices (3.99), subtotal (7.98), tax (1.04),
total (9.02), transaction date/time, survey URL and survey-code digits. The tax-base
text is still misread as 7.90 instead of 7.98. Other remaining errors include
small product identifiers/descriptions, phone/address digits, masked-card text,
the owner name, promotional wording, and a generated logo slogan that is not
supported by the reference. Decorative separator insertions count against the
score. These errors must not become automatic training labels.

## Implemented changes

- Optional `--correction paper`: detect a bright, low-saturation, elongated sheet,
  mask the surrounding background and crop with a margin. Morphology affects the
  segmentation mask only; source pixels inside the sheet are copied without
  reconstructing letters. No receipt-specific coordinates are embedded in code.
- Record the crop rectangle in source coordinates. OCR boxes remain relative to
  the named image variant. Ambiguous/no-paper detections fail explicitly and the
  comparison retains the original photo.
- Use float32 for GLM-OCR on CPU. This machine lacks native BF16 support; using the
  checkpoint's BF16 dtype was impractically slow. GPU dtype selection is unchanged.
- Optional `--engines glm-receipt`: first recognize the entire image; for images
  taller than twice their width and over 800 pixels high, reread the bottom 800
  pixels. Join on a substantial shared text anchor, retaining both raw passes,
  the crop box and trimmed overlap in metadata. If no reliable anchor exists,
  keep both texts and flag review. Empty/truncated passes also flag review.
  `glm` and `glm-receipt` belong to the same engine family, not independent votes.
- Resolve and record the downloaded GLM model commit as well as package versions.
- Report explicit character and word accuracy alongside CER/WER. Insertion-heavy
  output can have CER/WER greater than one; displayed accuracy bottoms out at zero.

Paper isolation is a heuristic for receipts on colored backgrounds, not a general
solution to folds or text hidden by glare. UVDoc remains independently available.

## Reproduction

Use a separate GLM environment, avoiding overlapping OpenCV distributions from
other engine profiles. A CPU-only PyTorch installation avoids pulling CUDA wheels:

```sh
python -m venv .venv-glm
. .venv-glm/bin/activate
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements/ocr-glm.txt -r requirements/ocr-preprocess.txt
OMP_NUM_THREADS=4 python -m app.receipt_lab \
  "tests/sample images/Fortinos_October 18, 2025.jpg" \
  --engines glm-receipt --correction paper --max-new-tokens 1600 \
  --glm-revision 2e85a62840ccac27daa451df36c736c4636b8628 \
  --truth receipt_data/transcripts/fortinos-2025-10-18.reference.txt \
  --output ocr_runs/fortinos-reproduction
```

This command compares original and isolated-paper variants. Each receives a full
pass, and the narrow paper variant also receives a bottom pass. The local transcript,
generated image variants and OCR outputs
are Git-ignored receipt evidence. Supply/review the transcript locally before
running the command in another checkout. For stable model weights, also pass the
resolved model commit via `--glm-revision`, as in the command above.

The measured CPU environment uses Python 3.12, torch 2.15.0+cpu, torchvision
0.29.2+cpu, Transformers 5.24.1 and four OpenMP threads. The final local report is
`ocr_runs/fortinos-final/report.json`; exploratory predictions and intermediate
images are in `ocr_runs/fortinos-review/`. Runtime is measured in minutes on this
CPU. The original-photo GLM pass took 506 seconds (8 minutes 26 seconds), with
85.08% character accuracy and 78.64% word accuracy, without hitting the token
limit. The final isolated-paper whole-plus-tail run took 218 seconds (3 minutes
38 seconds), reproduced 90.85% character / 89.81% word accuracy and completed
without truncation or overlap warnings. Both timings exclude model initialization.
The final report's metrics were recomputed from its saved text and matched
exactly; all eight documented key-text checks passed. No GPU accuracy/performance
claim is made.

Small synthetic tests cover pixel preservation, crop origin, ambiguity rejection,
variant coordinate spaces, CPU/GPU dtype selection, metric arithmetic, overlap
matching/failure, footer coverage and warning propagation. The
existing failure-handling and receipt tests also run without model downloads.
All 40 tests pass on Python 3.12. Both the test and GLM environments pass
`pip check`, and `git diff --check` is clean. A resolved GLM dependency list is
saved with the local final report as `requirements-resolved.txt`.

For visual review, open `ocr_runs/fortinos-final/review.html` locally. It places the
photo beside the frozen reference and OCR output, highlighting differences. The
same directory contains the plain `transcript.txt` and `verification.json` with
reference hash, recomputed metrics and explicit checks of the key text values.

This improvement is exposed in the receipt comparison CLI, not automatically
enabled in the legacy survey runner. It does not implement LLM fusion or training.
Before using it for self-learning, independently verify the transcript and evaluate
on receipts from other stores, cameras, lighting conditions and fold patterns.
