# Receipt recognition review and implementation

Review date: 2026-12-01. This covers the Python entry points, OCR and image processing,
parsers, vision merge, survey automation, utilities, dependencies, container files,
tests, images, saved outputs, and current documentation. Archived documents are
historical claims, not evidence of current recognition accuracy.

For the current flow, exact accuracy methodology, additional pip-based candidates
and missing components, see the [technical stack guide](TECHNICAL_STACK.md).

## Recommendation

Start with **Tesseract + PaddleOCR + GLM-OCR**, keeping each engine's evidence.
Evaluate **UVDoc as an optional geometric correction** against the original photo.
OpenOCR and docTR/PARSeq are optional additional recognition paths. Do not train or
choose an engine on the basis of visually pleasing restoration alone.

The new `python -m app.receipt_lab` command implements that comparison. It is
separate from the existing survey command, does not open websites, and does not
send receipts to a hosted inference service. Model packages can download weights
on first use. It does not implement fusion, fine-tuning, or automatic learning.

## Package decisions

The versions below were checked against PyPI metadata and published wheel source.
Adapter contracts were checked against those wheels and official documentation.
Package availability is distinct from validated recognition quality.

| Requested component | Python integration | Decision and limits |
| --- | --- | --- |
| PaddleOCR | `paddleocr==3.7.0`, CPU `paddlepaddle==3.3.1` | Included; PP-OCRv5 mobile detection + English mobile recognition with line scores and polygons. Apache-2.0 packages. |
| UVDoc | `paddleocr.DocPreprocessor` | Included; orientation classifier + UVDoc, yielding a corrected image for **all** selected engines. No separate `uvdoc` package is required. |
| DocRes | Official repository inference scripts and external checkpoints | Deferred: PyPI `docres` returns 404 and no maintained, official pip integration was verified. No repository clone, subprocess wrapper, or guessed dependency has been added. This is not a claim that no third-party wrapper exists. |
| GLM-OCR | `transformers==5.24.1`, `GlmOcrForConditionalGeneration`, model `zai-org/GLM-OCR` | Included as an independent local document recognizer, using `Text Recognition:`. The 0.9B model is MIT licensed; Transformers is Apache-2.0. No word boxes or calibrated confidence are invented. |
| GLM official SDK | `glmocr==0.1.5` | Verified package; not needed for direct in-process model inference here. Its document parsing pipeline adds layout processing; review configuration before using its hosted/self-hosted modes. |
| OpenOCR | `openocr-python==0.1.5` | Included as an optional mobile ONNX engine, Apache-2.0. Retains text, scores and boxes. The package's training tools are a later customization route. |
| PARSeq | `python-doctr==1.2.0`, `ocr_predictor(reco_arch="parseq")` | Included with docTR's DB detector. Apache-2.0 implementation. PARSeq recognizes text crops; it is not a whole-document detector or restoration model. **Do not install `parseq`: that PyPI project is unrelated spectroscopy software.** |

Sources:

- [PaddleOCR package](https://pypi.org/project/paddleocr/), [document preprocessing API](https://www.paddleocr.ai/main/en/version3.x/pipeline_usage/doc_preprocessor.html), [OCR API](https://www.paddleocr.ai/main/en/version3.x/pipeline_usage/OCR.html)
- [Official DocRes implementation and installation](https://github.com/ZZZHANG-jx/DocRes)
- [GLM-OCR model card and license](https://huggingface.co/zai-org/GLM-OCR), [Transformers integration](https://huggingface.co/docs/transformers/model_doc/glm_ocr), [SDK package metadata](https://pypi.org/pypi/glmocr/json)
- [OpenOCR package and Python examples](https://pypi.org/project/openocr-python/)
- [Original PARSeq project, including its docTR integration](https://github.com/baudm/parseq), [docTR package](https://pypi.org/project/python-doctr/)

## Running the comparison

Use Python **3.11 or 3.12**. The new profiles use Python 3.11+; this is stricter
than some of the upstream packages. Use separate virtual environments for optional
engine profiles initially: PaddleX installs `opencv-contrib-python`, OpenOCR/docTR
install `opencv-python`, and the existing app installs `opencv-python-headless`.
These distributions all provide `cv2`; pip does not detect their file overlap.
The Paddle adapter disables oneDNN/MKL-DNN because a real CPU run with Paddle
3.3.1 raised a `ConvertPirAttribute2RuntimeAttribute` error in PP-OCRv5.
A subsequent server-detector run was killed with exit 137 (consistent with memory
pressure). The adapter therefore selects the mobile detector explicitly and limits
the detector input longest side to 1600 pixels. This is a bounded baseline, not
an accuracy claim; retain full-resolution originals for recognition/capture review.
The profiles intentionally do not pull in the existing full application requirements.

```sh
python -m venv .venv
. .venv/bin/activate
# PowerShell activation: .venv\Scripts\Activate.ps1
python -m pip install -r requirements/ocr-paddle.txt
python -m app.receipt_lab "tests/sample images/Fortinos_October 18, 2025.jpg" \
  --engines tesseract paddle --correction uvdoc --output ocr_runs/fortinos-paddle
```

Tesseract also needs the system executable and English language data. On Debian/
Ubuntu: `apt-get install tesseract-ocr`. Paddle's OpenCV wheel may also need
`libgl1` and `libglib2.0-0`. For GPU Paddle, replace the CPU runtime with the
matching `paddlepaddle-gpu` wheel from the official installation guide; do not
install CPU and GPU runtimes together. GPU inference uses `--device gpu:0`.

Other profiles, each in its own environment:

```sh
python -m pip install -r requirements/ocr-glm.txt
python -m app.receipt_lab receipt.jpg --engines glm --output ocr_runs/receipt-glm

python -m pip install -r requirements/ocr-openocr.txt
python -m app.receipt_lab receipt.jpg --engines openocr --output ocr_runs/receipt-openocr

python -m pip install -r requirements/ocr-parseq.txt
python -m app.receipt_lab receipt.jpg --engines parseq --output ocr_runs/receipt-parseq
```

For correction without installing Paddle into every environment, recognize the
saved `ocr_runs/fortinos-paddle/uvdoc.png` in the other engine environment and retain
the parent report. Match its input hash to the parent's variant hash. Its local
`original` label means the supplied corrected file, not the camera original.
Multiple engines can share a process with `--engines tesseract paddle glm ...`
once their dependencies are reconciled. OpenOCR's supplied profile is CPU-only.

For GLM, install a matching PyTorch/torchvision build for the hardware before
resolving dependencies. CPU execution is supported by the adapter but may be slow.
Weights and runtime memory are additional to pip package size. Use
`--glm-revision <model-commit>` to freeze model weights and `--max-new-tokens` for
long receipts. Reaching the limit is recorded as a review warning. Other adapters
record model names/package versions; archive their downloaded weight checksums
and a resolved `pip freeze` before a formal benchmark. These profiles pin entry
packages, not every transitive dependency or model artifact.

Each new output directory contains:

- `original.png`: full-resolution, EXIF-oriented RGB copy; source file unchanged.
- `uvdoc.png`: corrected image, if correction succeeds. No thresholding or
  legacy perspective crop is applied before these learned models.
- `report.json`: source and variant hashes, dimensions, package/model identifiers,
  separate engine/variant text, segments, scores, timings, warnings and failures.

Coordinates belong to the named variant, not the camera original. No UVDoc inverse
warp is available here; cross-variant box alignment must not assume equal pixels.
Tesseract scores are divided by 100; other scores retain their original scale.
This does **not** make them comparable probabilities. GLM text has no segment scores.
Initialization (which can include downloads) is timed separately from inference.

Existing output directories are rejected. Reports are atomically checkpointed
before each engine and after each prediction; a leftover `running` status with
`active_operation` means an interrupted run, not a completed benchmark. Failures retain successful engine output;
the CLI exits 1 on missing/failed engines, empty recognition, correction failure,
or generation warnings. Exit 0 means inference completed, not that text is correct.
Reports and images are unredacted local evidence; `ocr_runs/`, `receipt_data/` and
`model_weights/` are ignored by Git. No LLM fusion runs implicitly.

## Findings in the existing application

| Priority | Finding and evidence | Consequence / action |
| --- | --- | --- |
| High | `main.py`'s robust path returns unredacted OCR while logs label it redacted; debug files use Windows backslashes and fixed filenames. | Sensitive text may be printed and images overwritten. Corrected here: redact legacy robust text and stop unconditional debug writes. Lab evidence remains explicitly unredacted. |
| High | `app/receipt_vision.py:merge_receipt_context` prefers any nonempty vision result on conflicts. Existing tests confirm this. | Conflicts are reported but the original values are lost from the returned context. Keep this legacy behavior separate from the evidence-preserving lab; replace it with grounded reconciliation before training on its output. |
| High | `runner.py` defaults to the full survey flow; `app/browser.py` attempts submission, uses generic first-element selectors, swallows fill errors and chooses maximum ratings. | This is not a receipt-labeling workflow. Use `--analyze` for the old CLI or the new lab. Survey behavior is outside this OCR change. |
| High | `fortinos-results.json` and `test-output.json` have null key fields and implausible basket entries despite long OCR strings. | Existing output length is not an accuracy measure. Treat these as failure examples, never ground truth. |
| Medium | `ocr_strong.py` picks a single result by length/keywords and tries many correlated Tesseract variants; its early variant cap can omit later candidates. | More passes are not independent engines or calibrated consensus. New lab preserves independent observations. |
| Medium | `preprocess.py` takes the first four convex-hull points for some contours, uses a flat homography, and estimates skew from Hough normal angles. | Crops can miss text and deskew can follow paper edges instead of baselines. Shape checks catch only gross failures. Prefer original-vs-UVDoc evaluation; legacy geometry still needs separate regression work. |
| Medium | Illumination correction subtracts a morphological opening from a light-paper image. | This can emphasize background/bright features rather than dark ink. Benchmark against division by a smooth light background before changing it. |
| Medium | `receipt_parser.py` treats matching name/number lines as items and always uses quantity 1; regex metadata uses narrow date/merchant formats and floating-point money. | Totals, IDs, weighted produce, returns, discounts and multi-line items need receipt-specific parsing and decimal arithmetic. |
| Medium | `Dockerfile` copies `app/` contents to `/app` but runs missing `main.py`; Compose's bind mount hides that issue. `main.py` itself has no CLI invocation. | The container command does not reliably run the app; port 8000 is exposed without an implemented API service. Needs a separate container correction. |
| Medium | `requirements.txt` is unbounded and includes unused FastAPI/LangChain services; no model/checkpoint lock exists. | Keep heavyweight OCR opt-in; new isolated profiles reduce installation ambiguity but are not full lockfiles. |
| Medium | Tests include scripts that write tracked `qr.png`/`test_receipt.png` during import and only print results. | Converted those smoke scripts to assertions and temporary/in-memory fixtures; new adapter and evaluation regression tests require no model downloads. |
| Low | `utils/ocr_utils.py` imports nonexistent `app.utils.timing` and uses a decorator factory as `@timeit`. | These helpers are not the main runtime path. Repair or remove before reuse. |
| Low | Survey templates are under `receipt-survey-agent/`, while `app/utils.py` looks under `data/`; no user profile is checked in. | Full survey setup is incomplete without separately supplied configuration. |
| Low | Architecture docs stated OCR wins conflicts and all tests were scripts. | Updated those statements to match implementation. |

## Wrinkles, bends and restoration

A flat perspective transform can fix a tilted planar receipt. It cannot flatten
local curves, folded ridges or rolled thermal paper. UVDoc predicts nonlinear
geometric correction; it is worth testing on these photos, but generic document
training does not guarantee performance on very narrow, long receipts.

Keep the original and corrected paths side by side. Measure line continuity,
missing characters, digit substitutions, item/price pairing and total extraction.
Avoid automatic crease inpainting across printed characters. Restoration can
erase dots/minus signs or turn ambiguous ink into plausible but wrong digits.
No method can reliably recover text hidden under a fold, cropped out, saturated by
glare, or lost in motion blur. Recapture is often the best outcome for those cases.

DocRes would add deshadowing/deblurring/appearance tasks beyond UVDoc geometry.
Revisit it only when a verifiable open-source pip package with compatible weights
and a stable Python API meets the dependency requirement. Do not represent the
existing contrast/sharpening functions as a DocRes equivalent.

## Building the receipt set

There are two 1542×2047 real photos, apparently of the same Fortinos transaction,
plus a synthetic receipt and QR image. The full photo has narrow text, folds, background texture and uneven illumination.
The closer photo captures only the lower receipt section: it cannot supply the
missing basket, total or header and needs its own visible-region transcript. They provide no independent test set
and no human-reviewed full transcripts. Existing JSON is machine output.

Begin with approximately **100–200 distinct physical receipts** for evaluation,
not a claim that this is enough to train a model. Include multiple merchants,
printers, languages/currencies in scope, long receipts, faint thermal ink, weighted
items, coupons, returns, blur, perspective, folds, shadows and glare. For a subset,
capture the same complete receipt flat in diffuse light and in a difficult condition.
Supplementary close-ups can help tiny print, but retain a complete photo and label
only the visible content of each capture.
Keep all photos/crops/augmentations of a physical receipt in the same split.

Use the [manifest example](receipt_manifest.example.json) as a labeling contract.
It is a specification, not a batch loader implemented by this command. Store
private photos and UTF-8 transcripts under `receipt_data/`. Record receipt ID,
capture ID, merchant family, difficulty tags, consent/source/license, reviewer,
review status, split and expected fields/items. Annotate word/line polygons when
preparing detector/recognizer training. Flag unreadable regions for recapture or
region-based evaluation; do not guess missing characters in the transcript.

Have a second reviewer check totals, tax, quantities and item prices. Lock a test
set before tuning. Split by physical receipt and also reserve merchant/layout
families to measure generalization. Crops and synthetically distorted copies must
not leak across splits. Public receipt corpora such as SROIE/CORD can supplement
the set after checking their licenses and domain fit; they are not included here.

```sh
python -m app.receipt_lab receipt_data/images/r001.jpg --engines tesseract paddle \
  --correction uvdoc --truth receipt_data/transcripts/r001.txt \
  --output ocr_runs/r001-eval
```

Implemented metrics: character error rate, word error rate and transcript exact
match, after Unicode NFC and whitespace normalization. Digits, punctuation and
case are retained. Error rates can exceed 1 because of insertions. Empty predictions
are scored as deletions; engine failures remain failures, not successful empty OCR.
Aggregate edit counts over reference lengths and report failure/coverage rates,
not just the mean of successful receipts. Field/item accuracy, localization scores,
cross-engine line alignment and corpus-level reporting remain future work.

## Grounded fusion and learning roadmap

1. Compare the engines on reviewed labels and measure which failures complement
   each other. Multiple Tesseract variants are one family of evidence. Paddle and
   OpenOCR may share architectural/training lineage; measure error correlation.
2. Align detections by line/geometry on the same image variant and preserve token
   alternatives. Do not concatenate every transcript or average unrelated scores.
3. Send only the aligned evidence to a local Qwen model served by Ollama (Ollama
   is the runtime, Qwen the model). The existing `LLM_BASE_URL`/`LLM_MODEL` support
   can be reused, but the current vision overwrite merge is not grounded fusion.
4. Require structured fields/items with source engine/segment references, exact
   supporting quotes, alternatives and abstention. Validate evidence references,
   decimal arithmetic, subtotal/tax/discount relationships and item-price pairing
   in Python. Keep original transcription separate from normalized interpretation.
   A coherent answer or balanced total is not proof of correct OCR.
5. Queue engine disagreements, low-confidence crops and arithmetic failures for
   human correction. Store reviewed corrections separately from predictions and
   record model/dataset versions. LLM output and engine majority vote are proposals,
   never automatically promoted to ground truth.
6. Fine-tune a crop recognizer first (Paddle, OpenOCR or docTR/PARSeq), then consider
   detection/restoration tuning if measurements justify it. Use versioned training
   snapshots, held-out evaluation and rollback. Promote a candidate only when it
   improves receipt-specific metrics without regressing clean receipts.

This is supervised improvement with active selection of examples. Autonomous
self-training is premature until labels, confidence calibration and promotion
criteria have been established.


## Validation

Run the model-free regression suite in a separate test environment:

```sh
python -m pip install -r requirements/test.txt
python -m pytest -q
```

The initial 25 collected tests passed on Python 3.12, including adapter contracts, EXIF
orientation, original/corrected evidence separation, missing-engine and correction
failures, interrupted-run recovery, invalid input handling, CLI warnings, empty OCR,
GLM prompt removal/truncation, monetary character errors,
legacy redaction, real Tesseract recognition and QR decoding. The test and Paddle
profile environments passed `pip check`; `git diff --check` also passed.

Tesseract was additionally run on both supplied real photos. The initial review
had no transcript and treated those runs as smoke checks. A subsequent
[Fortinos evaluation](FORTINOS_OCR_EVALUATION.md) added a frozen provisional visual
transcript, real GLM-OCR CPU inference, paper isolation and a second footer pass.
It reports character and word accuracy separately and documents remaining errors.
OpenOCR and docTR/PARSeq still have published-API/mock validation only. GPU
execution has not been validated in this environment.


The bounded PaddleOCR mobile profile and UVDoc completed a real CPU run on the
full Fortinos photo: Tesseract and PaddleOCR both returned text for the original
and corrected variants. The local report is
`ocr_runs/fortinos-paddle-mobile/report.json` (Git-ignored). This validates the
installed Python integration and image/result plumbing; it does not establish
whether UVDoc improves receipt accuracy. A reviewed transcript is still needed.
