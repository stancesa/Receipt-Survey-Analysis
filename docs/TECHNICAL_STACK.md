# Receipt OCR technical stack

Reviewed: 2026-12-01. This guide describes the implemented Python stack, the
evidence behind its accuracy numbers, and the components still needed for a
receipt-specific learning system. Package availability does not establish receipt
accuracy. The latest changes are in the comparison CLI, not automatically enabled
in the legacy survey runner.

The subsequent [external design review](RECEIPT_DESIGN_REVIEW.md) compares this
stack with GitHub/GitLab receipt projects, CORD/SROIE, Stack Overflow discussions
and official tooling documentation. It provides source links, dependency checks,
an experiment matrix and a proposed implementation sequence. Its recommendations
are not new runtime features or benchmark results.

## What runs today

```mermaid
flowchart TD
    A[Receipt photograph] --> B[EXIF orientation and RGB copy]
    B --> C[Original image]
    B --> D[Optional paper isolation OR UVDoc]
    C --> E[Selected OCR adapters]
    D --> E
    E --> F[Separate text, geometry, warnings and metadata per engine and variant]
    F --> G[Local report.json and image evidence]
    F --> H[Transcript evaluation]
    R[Separately reviewed reference transcript] --> H
    H --> I[CER, WER, character and word accuracy, exact match]
```

The reference enters evaluation only; recognizers never receive it. The diagram's
reviewed reference is the desired labeling process. The current Fortinos reference
is still provisional, as explained below. No consensus, Qwen reconciliation or
training runs inside this flow.

| Layer | Implementation | Behavior and validation status |
| --- | --- | --- |
| Runtime and images | Python 3.11+, Pillow, NumPy, optional OpenCV | Local Python process; measured on Python 3.12 CPU. Heavy engine imports are lazy. |
| Comparison and evidence | `app.receipt_lab` | Runs each selected engine on original and optional corrected variants; saves source hashes, model/package versions, timings, text, segments and warnings. |
| Tesseract | `pytesseract` plus system Tesseract and English data | Real receipt inference tested. Lab uses PSM 6; legacy robust OCR uses additional correlated passes. |
| PaddleOCR | `paddleocr==3.7.0`, `paddlepaddle==3.3.1` | Tested PP-OCRv5 mobile detector + English mobile recognizer, line orientation, scores and polygons. Current bounded CPU configuration avoids the server-detector memory failure and oneDNN incompatibility observed here. |
| GLM-OCR | `transformers==5.24.1`, PyTorch, `zai-org/GLM-OCR` | Real CPU inference tested. Generative document transcription with `Text Recognition:`; no word boxes or calibrated confidence. CPU uses float32. |
| GLM receipt strategy | `glm-receipt` adapter | Same GLM model, with a second bottom-image pass on long receipts. Real end-to-end evaluation completed. It is not another independent engine. |
| OpenOCR | `openocr-python==0.1.5`, mobile ONNX inference | Adapter and optional requirements implemented; API/mock checks only. Receipt-model inference has not been validated here. |
| PARSeq via docTR | `python-doctr==1.2.0`, DB ResNet50 detection + PARSeq recognition | Adapter implemented; API/mock checks only. PARSeq recognizes crops; the DB detector supplies their locations. The unrelated PyPI package `parseq` must not be used. |
| UVDoc | `paddleocr.DocPreprocessor` | Real CPU correction tested; orientation plus nonlinear geometric correction. Correction quality must be judged by downstream transcription. |
| DocRes | No installed adapter | Deferred: the earlier package review did not verify a suitable official open-source pip integration. Repository scripts alone do not satisfy the dependency requirement. |
| Qwen/Ollama | Existing optional OpenAI-compatible vision/LLM client | Available in the legacy application, not wired into the lab as multi-engine fusion. Qwen is a model family; Ollama is a serving runtime. No receipt self-learning is implemented. |

Use one optional [requirements profile](../requirements/) per environment initially.
Paddle, docTR/OpenOCR and the base app can install different OpenCV distributions
that all provide `cv2`; pip's dependency check does not detect overlapping files.
Pip installation also does not include all model weights or system Tesseract.
Weights may download on first use. See the [package review](RECEIPT_OCR_REVIEW.md)
for licenses, sources and installation constraints.

## How the improved receipt path works

`--correction paper` identifies an elongated, bright, low-saturation sheet against
the background. It crops with a margin and whites out the surrounding background.
Morphology changes the segmentation mask; retained paper pixels are copied rather
than reconstructed. The crop rectangle is recorded in source-image coordinates.
Missing or ambiguous paper detection produces a warning and retains the original
comparison. This heuristic is not learned receipt segmentation or dewarping.

`--engines glm-receipt` recognizes the whole supplied image first. If its height
exceeds 800 pixels and twice its width, it also recognizes the bottom 800 pixels.
A shared text anchor joins the observations. Matching ignores case/whitespace,
but output retains recognized characters; no reference-based spelling or number
corrections occur. Both raw passes, the crop box and replaced overlap are retained
in metadata. A missing overlap retains both texts and flags review; empty,
truncated or failed passes also flag review. Fixed crop size and text matching are
heuristics: they do not guarantee that every line is covered or that every seam
is correct. The second pass targets footer omission, not arbitrary middle-page gaps.

`--correction uvdoc` is a separate alternative. The CLI currently accepts only
one correction method, so paper isolation followed by UVDoc is not a built-in
chain. It can be evaluated through saved intermediate images while retaining
parent reports and hashes. OCR boxes belong to the named image variant. There is
no UVDoc inverse warp for automatically matching its boxes to the original photo.

On this photo, Paddle character accuracy was 67.38% on the original and 66.15%
after full-photo UVDoc. Deblurring trials also failed to justify a default change.
The adopted improvement uses paper isolation and GLM, not proven crease removal.
Folds hiding ink, glare clipping pixels and motion blur may require recapture;
generative restoration can invent plausible characters.

## What the accuracy is compared against

The reported **90.85% is character accuracy against a provisional transcript I
visually transcribed from enlarged regions of this one Fortinos photograph**.
It is not agreement with Paddle, Tesseract, GLM, an LLM answer, an external receipt
database or a merchant record. The transcript was frozen before scoring the new
recognition experiments and was not adjusted to match their output.

Local reference: `receipt_data/transcripts/fortinos-2025-10-18.reference.txt`.
The adjacent `.reference.json` records ambiguous text and expected key values.
Its SHA-256 is
`6941a0cb91d8be1f071afc244655d2e1ab44561b601cf6d2f554a9cb56194ed6`.
Reports and references are Git-ignored, so another checkout needs its own local
copy to reproduce this exact score.

The reference is **not independently human-verified**. Phone/street digits, product
identifiers, masked-card characters, payment identifiers and tiny footer text are
uncertain. Label errors can move the score in either direction. The receipt was
also used to choose preprocessing and recognition strategies; it is a development
example, not held-out validation. Multiple photos/crops of the same transaction
do not provide independent test receipts.

The scorer in [ocr_evaluation.py](../app/ocr_evaluation.py) uses Levenshtein edit
distance: substitutions, insertions and deletions each cost one. It normalizes
Unicode to NFC and collapses whitespace; case, punctuation and digits remain
significant. It compares the entire linear transcript, not the positions of words.

```text
CER = character edit distance / reference character count
WER = word edit distance / reference word count
character accuracy = max(0, 1 - CER)
word accuracy      = max(0, 1 - WER)
exact match        = normalized prediction equals normalized reference
```

Insertion-heavy output can have CER/WER greater than 1. Accuracy is clamped at 0,
not interpreted as a calibrated probability that a field or receipt is correct.

| Final isolated-paper result | Evidence |
| --- | --- |
| Character accuracy | `1 - 119 / 1300 = 90.85%` |
| Word accuracy | `1 - 21 / 206 = 89.81%` |
| Transcript exact match | False |
| Key text checks | Both prices, subtotal, tax amount, total, date/time, survey URL/code and final footer matched the provisional expected text. |
| Remaining errors | Tax base reads 7.90 rather than 7.98; small identifiers, owner name, promotional words and a generated slogan also differ. |

The reference excludes an unreadable logo slogan, decorative separator rows,
QR/barcode graphics and repeated `pts` artwork. Printed barcode digits and the main
Optimum text are included. Extra OCR decorations still count as insertions; there
is no automatic region exclusion or matching decoration filter. The annotation
policy therefore affects the score and must be standardized before a corpus study.

The eight local key-text checks are ad hoc checks for this receipt, not an
implemented general field-extraction benchmark. Overall character accuracy weights
all characters equally: long promotional paragraphs can conceal important price,
quantity or tax mistakes. It neither measures item/price pairing nor QR decoding.
**The result clears a 90% character threshold only; word accuracy remains below
90%, and general receipt accuracy has not been established.**

Recomputed scores and the reference hash match the saved final report. The original
GLM photo scored 85.08% character / 78.64% word accuracy in 506 seconds; the
isolated-paper whole-plus-tail path took 218 seconds on CPU. Both completed without
truncation warnings. See [the detailed evaluation](FORTINOS_OCR_EVALUATION.md).

## Other open-source pip stacks worth evaluating

These are additional candidates, not installed adapters or measured improvements.
Package metadata was checked on 2026-12-01. The current GLM dependency remains
pinned; this review does not silently upgrade it or add another runtime.

| Candidate | Python/package route | Potential contribution and limits |
| --- | --- | --- |
| **EasyOCR** | `easyocr==1.7.2`, Apache-2.0; `easyocr.Reader(['en']).readtext(image)` | Additional end-to-end detector/recognizer with boxes and scores. A useful next candidate for complementary errors; independence and receipt quality must be measured, not assumed. |
| **docTR with CRNN** | Existing `python-doctr==1.2.0`, Apache-2.0; `ocr_predictor(det_arch='db_resnet50', reco_arch='crnn_vgg16_bn', pretrained=True)` | Tests an alternative crop recognizer while holding the detector fixed. Useful for separating detection failures from recognition failures. Shares detector/tooling with the PARSeq path; not a fully independent stack. |
| **RapidOCR** | `rapidocr==3.10.0` plus a supported runtime such as pip `onnxruntime`; `from rapidocr import RapidOCR` | Candidate CPU/deployment path. The checked wheel defaults to Paddle-derived PP-OCRv6 ONNX detection/recognition and documents Apache-2.0 code and listed model artifacts. Paddle lineage means another wrapper is not an independent vote. Explicitly select and pin language/model configuration. |

First measure the already implemented OpenOCR and PARSeq adapters on reviewed
receipts. Then add EasyOCR if complementary errors justify another engine. Use
RapidOCR for a measured runtime/model comparison rather than increasing a vote
count. An updated Paddle checkpoint is also a model experiment, not a new family
of independent evidence.

Sources: [EasyOCR package and Python examples](https://pypi.org/project/easyocr/1.7.2/),
[docTR package and CRNN example](https://pypi.org/project/python-doctr/1.2.0/),
[RapidOCR package](https://pypi.org/project/rapidocr/3.10.0/),
[RapidOCR documentation](https://rapidai.github.io/RapidOCRDocs/).
RapidOCR's checked wheel contains `config.yaml`, `default_models.yaml` and
`MODEL_LICENSES.md`, which document the model family, artifact hashes and licenses.

## What is still missing

| Gap | Why it matters | Next implementation or evaluation |
| --- | --- | --- |
| Independently verified labels and a held-out corpus | One tuned example cannot establish general accuracy; uncertain labels limit this score. | Start with 100–200 distinct receipts across merchants, folds, faint ink, languages and lighting. Independently review labels; keep all captures/crops of each receipt in the same split and reserve unseen layouts. This is an evaluation starting point, not a training-size guarantee. |
| Unreadable-region and annotation policy | Guessing damaged characters contaminates ground truth; decorative text changes scoring. | Label visible regions and uncertainty, standardize logo/separator/reading-order policy, and support region-aware evaluation. The current scorer does not mask uncertain spans. |
| Batch evaluation and meaningful receipt metrics | Current CLI scores one image and has no corpus acceptance gate. | Add pooled edit counts, failure/coverage rates, per-receipt distributions and uncertainty estimates, exact monetary/date/ID fields, item/quantity/price pairing, critical-digit errors and performance by difficulty. |
| Capture quality and completeness checks | A good-looking crop can still lose a receipt edge or omit tiny text. | Detect blur, clipping, glare and missing regions; request recapture when necessary. Evaluate flat/difficult paired captures. Existing paper isolation is heuristic. |
| Robust text localization and alignment | Folded lines and price columns break reading order; GLM has no word boxes. | Evaluate detector recall and line ordering; retain per-token alternatives and same-variant geometry. Test middle-region omissions and crop seams, not only footer recovery. |
| Measured engine diversity and calibrated confidence | Scores from different models are not comparable probabilities; shared weights create correlated mistakes. | Measure joint failures on reviewed labels and calibrate confidence. Treat GLM passes as one family and track Paddle/OpenOCR/RapidOCR model provenance. |
| Evidence-grounded fusion | A fluent LLM can repair grammar while inventing a price or product. | Align text first; require fields with exact source quotes, engine/segment references, alternatives and abstention. Validate references and decimal arithmetic in Python. Agreement or balanced totals alone do not prove correctness. |
| Structured receipt parsing | Legacy regex parsing defaults quantity to 1 and does not fully handle returns, discounts, weight or multiple tax rates. | Build a receipt schema and separately evaluate extraction, normalization and arithmetic. Preserve raw text alongside interpretations. |
| Review, training and model promotion | Predictions are not reliable training labels. | Store human corrections separately, select disagreements for review, version datasets/checkpoints, fine-tune a crop recognizer first, and require held-out improvement with rollback before promotion. |
| Operational and regression coverage | Forty passing tests verify software behavior, not receipt-model quality. Optional engines and GPU paths have limited validation. | Run OpenOCR/PARSeq inference, add receipt-based regression evaluations, pin model artifacts and resolved dependencies, and measure memory/latency on target hardware. |

Ollama could serve a local Qwen model for the proposed fusion stage. The existing
legacy vision merge instead prefers nonempty vision fields over OCR values and
reports disagreements; it does not retain all alternatives in its merged result.
That behavior should not feed automatic training. The intended learning loop is
prediction → review queue → human correction → versioned training → held-out
evaluation → controlled promotion. None of those training stages is implemented
by the receipt lab today.

## Design direction after external comparison

Keep the engine adapters and develop a shared receipt representation containing
captures, image variants, OCR segments, regions, rows, field candidates and reviewed
corrections. CORD's item/group annotations and Docling's unified representation
support retaining structure; invoice2data shows the value of separating text
readers from parsing. Stack Overflow receipt discussions likewise identify layout
and item/price relationships as a separate problem from reading characters.

The GitLab CBS/ONS project separates image processing, parsing and product
classification. The GitLab Grocy parser demonstrates useful feedback through
reviewed merchant/product mappings. These support a staged learning design:
first learn approved mappings and collect labels, then evaluate supervised model
updates. Neither project proves accuracy on our receipt photos.

| Priority | Proposed change | Why it precedes more models |
| --- | --- | --- |
| 1 | Versioned evidence contract, independently reviewed corpus and batch field/item evaluation | Establishes where failures occur and prevents tuning against one receipt. |
| 2 | Semantic zones, row/column relationships, multiline items and decimal validation | Fixes usable receipt data when OCR text is already readable; avoids treating loyalty/promotion/tender values as purchased items. |
| 3 | Coverage-aware crops, optional correction chains and bounded alternate-engine retries | Targets missed or ambiguous regions and measures the quality/latency tradeoff instead of always rerunning every model on the full photo. |
| 4 | Review events and merchant/product mappings | Provides traceable improvement without treating model predictions as training truth. |
| 5 | Optional local Qwen candidate resolution, followed by supervised training | Adds schema-constrained output with exact evidence references, abstention, held-out evaluation and rollback. |

Retain `receipt_lab` as the exhaustive comparison tool. A future recognition
orchestrator should reuse its adapters but use a calibrated routing policy and a
finite time/pass budget. Both quality among accepted receipts and acceptance
coverage must be reported; a system that rejects everything has not improved.

An LLM response must validate against observed candidates and source spans, not
merely parse as JSON or balance a total. Preserve original text beside normalized
products, categories and amounts. Record unavailable UVDoc coordinate mappings
explicitly rather than inventing original-photo boxes. Keep product classification
downstream of receipt extraction, with separate labels and metrics.

The recommended next implementation is the evidence/batch-evaluation foundation
plus a minimal row-aware parser. See the [design review](RECEIPT_DESIGN_REVIEW.md#implementation-sequence-for-this-repository)
for proposed module boundaries, acceptance evidence and the experiments needed
before adopting further packages. The current runtime remains as documented above.

## Entry points, contracts and reproduction

| Entry point | Inputs | Outputs |
| --- | --- | --- |
| `run_comparison` in [receipt_lab.py](../app/receipt_lab.py) | Image path, engine names, new output directory; optional correction, device, reference text, GLM revision and token limit | Report dictionary plus `report.json` and image variants; failures are recorded per engine/variant. The reference is used only by the scorer. |
| `predict(path)` in [ocr_engines.py](../app/ocr_engines.py) | One supplied image variant | `Prediction(text, segments, warnings, metadata)`; segment confidence/geometry exist only when the engine supplies them. |
| `PaperCorrector.correct(source, target)` in [receipt_image.py](../app/receipt_image.py) | Source image and output path | Saved isolated image and crop/method metadata; ambiguous segmentation raises an error. |
| `transcript_metrics(reference, hypothesis)` | Reference and recognized strings | CER, WER, character/word accuracy, edit counts, reference lengths and normalized exact match; rejects an empty reference. |

After installing the appropriate isolated environment, use:

```sh
# Tesseract + Paddle comparison, including UVDoc. Requires system Tesseract.
python -m app.receipt_lab receipt.jpg --engines tesseract paddle \
  --correction uvdoc --truth receipt_data/transcripts/receipt.txt \
  --output ocr_runs/receipt-paddle

# Run separately in the GLM environment, with optional paper preprocessing installed.
OMP_NUM_THREADS=4 python -m app.receipt_lab receipt.jpg --engines glm-receipt \
  --correction paper --max-new-tokens 1600 \
  --glm-revision 2e85a62840ccac27daa451df36c736c4636b8628 \
  --truth receipt_data/transcripts/receipt.txt --output ocr_runs/receipt-glm
```

Output directories must be new. A correction still compares against the original,
so the second command includes the expensive full-photo baseline. Omit `--truth`
to collect predictions without computing accuracy. A successful exit means the
inference completed without the tracked warnings, not that it exceeded an accuracy
threshold. There is no automatic best-engine selector or threshold gate.

For the exact tested input, installation, timings and local visual review, follow
[Fortinos reproduction](FORTINOS_OCR_EVALUATION.md#reproduction). Existing application
and survey behavior is described separately in the [pipeline overview](PIPELINE_OVERVIEW.md).
