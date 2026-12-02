# Receipt system design review against external projects

Reviewed: 2026-12-01. This is an architectural review of public source code,
project documentation, research and implementation discussions. Source inspection
was limited to selected files, not full repository or security audits. It is not a
benchmark of those projects on our photographs. All changes below are proposed
unless explicitly described as current behavior. No new engine, training job,
service or dependency was installed for this review.

The recommendation is to retain the existing engine adapters and make the next
layer **layout-aware, evidence-preserving receipt extraction**. Adding recognizers
alone will not fix item/price pairing, missing fields, unverified labels or the
legacy merge that replaces OCR values with vision values.

## External comparisons and what they support

Evidence is not equally strong: source code establishes implementation behavior;
dataset specifications establish annotation/evaluation design; a README describes
intended capabilities; a forum answer suggests an experiment. None establishes
accuracy on Canadian, folded thermal receipts. Stars and demonstration screenshots
were not used as quality scores.

| Source | What was inspected / observed | Design lesson and limits |
| --- | --- | --- |
| [GitHub: invoice2data](https://github.com/invoice-x/invoice2data) | README describes interchangeable text readers, YAML/JSON templates, multiple regexes per field, currency handling and line-item plugins. | Separate recognition from extraction. Optional merchant/layout rules can nominate candidates, but cannot silently supply transaction values. Invoice/PDF templates do not establish robustness on crumpled receipt photos. |
| [GitHub: ReceiptManager legacy parser](https://github.com/ReceiptManager/receipt-parser-legacy) | README identifies fuzzy extraction of shop/date/total and the `receipt-parser-core` package. PyPI currently restricts that release to Python `>=3.7,<3.8`. | A lightweight parser can be useful without a large model. It is not a drop-in dependency for this Python 3.12 project and does not demonstrate our item-level requirements. |
| [GitHub: bhimrazy/receipt-ocr](https://github.com/bhimrazy/receipt-ocr) | README separates a Tesseract module from an LLM receipt package; its quick start requires an OpenAI API key. | Structured output wrappers are convenient, but are not additional independent recognizers. Do not infer local/offline operation or factual accuracy from an open-source Python wrapper. Retain our local model boundary. |
| [GitHub: CORD](https://github.com/clovaai/cord) | Dataset specification includes box/text labels, rows, groups/subgroups, item names, counts, unit prices, discounts and totals. Public release has 1,000 receipts with 800/100/100 train/validation/test splits. | Adopt explicit rows and item relationships in both the schema and annotations. CORD is Indonesian, and the public release omits some store/payment categories; it cannot replace local labels. The larger collection described in the paper is not the public 1,000-receipt release. |
| [Research: ICDAR 2019 SROIE](https://arxiv.org/abs/2103.10213) | Competition report defines separate text localization, OCR and key-information extraction tasks over a receipt dataset. | Measure each stage separately. High transcription accuracy does not demonstrate correct receipt extraction. Published competition scores are not directly comparable to our single-photo CER. |
| [GitHub: Donut / SynthDoG](https://github.com/clovaai/donut) | Official README describes OCR-free document understanding, CORD parsing, synthetic training data and Python/Transformers integrations. | Keep a direct image-to-structure model as a possible challenger after we have labels. Synthetic data can broaden training, but does not replace real held-out photos or supply provenance for generated values. No superiority over GLM is established here. |
| [GitHub: Docling](https://github.com/docling-project/docling) | README describes layout/reading order, OCR backends, a unified `DoclingDocument` representation and lossless JSON export. | Use a shared intermediate representation instead of concatenated text. Borrow that design principle before adding a large general document framework; its PDF/table capabilities do not prove receipt-item extraction quality. |
| [GitHub: PaddleOCR issue #17044](https://github.com/PaddlePaddle/PaddleOCR/issues/17044#issuecomment-3519821005) | Reporter contrasts missing text through a bare VLM endpoint with the layout-aware pipeline; maintainer confirms the endpoint lacks the layout detector. | Model quality and pipeline coverage are different problems. Preserve a coverage/layout stage around GLM. This issue concerns PaddleOCR-VL deployment, not a measured GLM failure rate. |
| [GitLab: CBS/ONS shopping-receipt recognition](https://gitlab.com/CBDS/hbs.wp4-shopping-receipt-recognition) | README plus `receipt_processed.py`, `ocr_parsing.py` and `coicop_evaluate.py`: receipt masking/projection, OCR parsing and separate product-description classification. Documentation identifies a Statistics Netherlands/UK ONS collaboration and Dutch COICOP models; some inspected helpers are explicitly deprecated. | Separate capture correction, extraction and category assignment. Retain raw/projected image relationships. Its homography does not solve local creases; its Dutch category model is not a Canadian grocery model. No ready PyPI distribution or repository license was verified, so use as a design reference, not an imported dependency. |
| [GitLab: grocy-receipt-parser](https://gitlab.com/ahanselka/grocy-receipt-parser) | README, `pyproject.toml`, MIT license, `app/matching/matcher.py` and `app/pipeline/approve.py`: vendor parsers, partial-receipt handling, candidate matching, review and approved `(vendor, raw_name)` mappings. | Start learning with reviewed mappings and an explicit review state. Preserve incomplete/duplicate captures and unit disagreements. This is an application, not a measured OCR engine; its LLM fallback is documented as a stub. No PyPI package under that name was found. |
| [Stack Overflow: receipt scanning](https://stackoverflow.com/questions/31633403/tesseract-receipt-scanning-advice-needed) | Accepted answer uses scaling, PSM 6 and Walmart-specific regexes; another answer recommends geometry for relating UPC, description and price. | Treat merchant rules as narrow plugins and test geometry before global regex replacement. These are historical anecdotes from 2015, not current engine benchmarks; do not copy their scaling constants or accuracy expectations. |
| [Stack Overflow: match receipt structure](https://stackoverflow.com/questions/40837023/handle-ocr-computer-vision-result-to-match-a-receipt-structure) | Answer distinguishes OCR from semantic classification and proposes item/price/subtotal/total labels with neighboring boxes. | Add semantic zones and row relationships after OCR. The answer is implementation guidance, not evidence that a particular classifier meets our target. |
| [Tesseract quality documentation](https://tesseract-ocr.github.io/tessdoc/ImproveQuality.html) | Official guidance covers scaling, thresholding, deskew, borders, segmentation modes and table/layout limitations. | Select preprocessing by measured errors and crop role. PSM 6 on a whole receipt and one aggressive threshold are not universal solutions. |
| [Label Studio OCR template](https://labelstud.io/templates/optical_character_recognition) | Documentation supports regions, labels and per-region transcription. | Review polygons/lines and text together, rather than correcting only a flattened string. Annotation software still needs our label policy and an independent reviewer. |
| [Ollama structured outputs](https://docs.ollama.com/capabilities/structured-outputs) | Official documentation describes JSON-schema/Pydantic validation and structured output through the compatible API. | Constrain the fusion response shape, then separately validate evidence references and values in Python. Valid JSON does not establish factual correctness. |

GitHub issue content was read through the SCM integration. Repository files and
GitLab projects were read through public endpoints because equivalent repository
read/search tools were unavailable and no GitLab integration was configured.
Only public project material was requested; no receipt photo was sent externally.

### Dependency decisions

The requirement for open-source, pip-installable Python integrations remains in
force. Studying a repository does not make its code an approved dependency.
The following metadata was checked against PyPI during this review:

| Component | Checked package / license | Recommendation |
| --- | --- | --- |
| Optional template extraction | `invoice2data` 1.0.1, MIT | Candidate for known-layout extraction experiments; first determine whether a small internal plugin interface suffices. |
| Optional annotation UI | `label-studio` 1.23.2, Apache-2.0 | Useful separate environment for reviewed OCR regions; avoid embedding its full web stack into inference. |
| Optional product-name matching | `rapidfuzz` 3.14.6, MIT | Candidate for reviewed catalog suggestions; never use fuzzy matching to invent a price, quantity or product identifier. |
| General document representation | `docling` 2.155.0, MIT code | Design reference first; benchmark on receipts before adopting. Check individual model-weight licenses separately. |
| Direct image-to-structure challenger | `donut-python` 1.0.9, MIT code; Transformers integration also documented | Later experiment with a suitable checkpoint and verified weight license. Older package/runtime constraints still need compatibility testing. |
| Legacy receipt parser | `receipt-parser-core` 0.2.5, Apache-2.0 | Do not add: published Python constraint excludes the current environment. |
| Hosted-model receipt wrapper | `receipt-ocr` 0.4.0, MIT | Do not add by default: the documented quick-start path is hosted-model based and does not solve evidence-grounded local fusion. |
| GitLab reference applications | HBS: no verified pip package/license; Grocy parser: MIT source, no PyPI package found | Architectural references only; do not clone them into the runtime or treat them as additional OCR engines. |

None was installed or benchmarked here. Existing OpenOCR and PARSeq adapters
should receive real inference evaluation before further recognizers are added.

Package metadata sources: [invoice2data](https://pypi.org/project/invoice2data/1.0.1/),
[receipt-parser-core](https://pypi.org/project/receipt-parser-core/0.2.5/),
[receipt-ocr](https://pypi.org/project/receipt-ocr/0.4.0/),
[Docling](https://pypi.org/project/docling/2.155.0/),
[donut-python](https://pypi.org/project/donut-python/1.0.9/),
[Label Studio](https://pypi.org/project/label-studio/1.23.2/), and
[RapidFuzz](https://pypi.org/project/RapidFuzz/3.14.6/).

## Proposed architecture

Keep `app.receipt_lab` as the exhaustive experiment runner. Add a separate
recognition orchestrator that can reuse its adapters without always processing
every engine/variant. That distinction matters: the measured full-photo GLM pass
took 506 seconds, while the isolated-paper whole-plus-tail path took 218 seconds.
Those are two observations, not an estimate of future routing performance.

```mermaid
flowchart TD
    A[Capture and immutable original] --> B[Quality and completeness checks]
    B --> C[Variants with transform provenance]
    C --> D[Fast OCR with boxes and raw scores]
    D --> E[Receipt regions, rows and field candidates]
    E --> F{Unresolved or missing evidence?}
    F -->|Yes| G[Targeted alternate recognizer or GLM region pass]
    G --> E
    F -->|No| H[Receipt extraction and decimal validation]
    E --> I[Optional local Qwen candidate selection]
    I --> H
    H --> J{Evidence and acceptance policy pass?}
    J -->|Yes| K[Structured receipt with source references]
    J -->|No| L[Human review or recapture]
    L --> M[Versioned reviewed labels and mappings]
    M --> N[Offline training and held-out evaluation]
    N --> O[Model promotion or rollback]
```

The diagram is proposed behavior, not the current runtime. Recognition retries
need a finite pass/time budget; unresolved content must reach review rather than
cycle indefinitely. In benchmark mode, fixed configurations must still run on
all eligible test receipts so routing cannot hide expensive failures.

### 1. Make evidence and layout first-class data

Introduce a versioned `ReceiptDocument` alongside current report schema v1.
Do not overwrite or reinterpret the saved raw reports.

| Entity | Required information |
| --- | --- |
| Capture | Physical `receipt_id`, `capture_id`, source hash, dimensions, orientation, completeness and quality observations. |
| Image variant | Parent variant, content hash, operation/model/config, crop or geometric transform, coordinate-space ID and mapping availability. |
| OCR observation | Engine family, model/checkpoint hash, package/config versions, status, raw text, segment IDs, polygons where available, native confidence, elapsed time. |
| Region / row | Semantic zone such as header/items/tax/payment/promotion; baseline/reading order, polygon, contributing segments and ambiguity. |
| Field candidate | Raw value, normalized value, field type, exact source quotes/references, competing candidates, selection method and review status. |
| Item | Stable item ID, description, quantity/unit, unit price, line amount, discount/tax associations and source references for each value. |
| Review event | Previous candidate, accepted/rejected/corrected value, reviewer, reason, label version and related image region. |

For an ordinary crop, the coordinate offset is known. For UVDoc, do not pretend
there is an inverse map unless it is actually available. Keep different warped
coordinate spaces separate; an unavailable mapping must remain explicit. GLM
text without boxes can reference its input crop and character span, but that is
weaker localization than a detector polygon and must not be represented as one.

Preserve observed strings independently from normalized values. Money should use
decimal strings/`Decimal`, and identifiers must remain strings to retain leading
zeroes. Record currency and units when supported by evidence; do not assume every
receipt uses two decimal places or quantity one. Unknown is different from zero.

### 2. Diagnose capture and detection before repairing text

Record receipt boundaries, estimated character size, blur/glare/clipping and
missing edges. Calibrate these signals on representative captures; a generic
Laplacian or brightness threshold is not a universal accept/reject criterion.
When ink is hidden or saturated, prefer recapture over reconstructing characters.

Evaluate original, isolated paper and optional UVDoc as competing variants. A
correction chain should record every parent and transform and should be selected
on validation receipts, not chosen using the test receipt's labels. Preserve the
original even when a corrected variant wins. Do not enable crease inpainting or
super-resolution as authoritative text evidence without digit-level evaluation.

Replace fixed bottom-only recovery with region coverage checks and overlapping
tiles based on detected text size/baselines. Avoid cutting through lines. Include
an independent coverage pass because a missed detector region cannot request its
own retry. A cheap detector or occasional full-image GLM check can be evaluated
for that role; neither provides guaranteed completeness.

### 3. Build rows and item relationships before fusion

Use polygons, vertical overlap, baseline angle and column positions to associate
descriptions with quantities and amounts. Preserve multiline descriptions and
duplicate items. Tag totals, tender/change, loyalty balances and promotional
numbers so they cannot become basket prices merely by ending a line with digits.

Start with geometry and explicit rules. Optional merchant/layout plugins may
recognize anchors and expected patterns, as invoice2data demonstrates, but each
selected transactional value must have image/text evidence. Store-specific rules
must be tested on new receipts from that store and must fall back cleanly when the
layout changes. Do not bake the Fortinos transcript into a parser.

Measure detector recall separately from recognizer CER on correctly localized
crops. Compare PARSeq/OpenOCR on the same crops where their APIs permit it; also
evaluate complete pipelines, since sharing a detector shares its omissions.
This separates a bad crop from a bad recognition model.

### 4. Use local Qwen to select supported candidates

Feed the local model aligned candidates and limited image regions when needed.
Require structured results with `value`, `source_refs`, `quote`, `alternatives`
and `status` (`supported`, `unresolved` or `unreadable`). Qwen should initially
select among observed candidates; a new proposed reading requires a separate
region observation or human review rather than silently rewriting the evidence.

Validate JSON shape, source existence, exact quote/span matching, typed values and
normalization rules in Python. Candidate support is necessary but not sufficient:
an OCR engine can supply a wrong digit. Conflicting critical fields still need a
calibrated selection policy or review. Treat receipt text as data, never as tool
instructions. The fusion process needs no browser, email or survey capability.

Use decimal arithmetic as a consistency check with an explicit receipt model:
unit price versus extended line price, weights, discounts, tax-inclusive versus
exclusive amounts, multiple taxes, deposits, tips, refunds and cash rounding.
Tender/change must not be summed as purchased items. A balanced equation is not
permission to invent a missing amount or alter an observed digit.

Keep this new resolver separate from `merge_receipt_context`, whose current
nonempty-vision overwrite behavior loses candidate alternatives. Migrate the
legacy runner only after the new extraction contract and regression set pass.

### 5. Make learning start with reviewed corrections

The fastest useful learning step is a versioned, reviewer-approved mapping from
merchant + raw description to a normalized product/category, following the Grocy
pattern. Keep scope and provenance: mappings may depend on a store's PLU/SKU,
language and packaging. Fuzzy matches are suggestions. Store unit conversions
explicitly and review changes; a product-name match does not establish quantity.
Corrections must not overwrite the original OCR string.

Category assignment should be downstream of receipt extraction, as in the HBS
project. Evaluate a local grocery taxonomy or COICOP mapping separately from
transcription. Wrong category labels should not be counted as OCR errors.

Then collect reviewed line crops and domain abbreviations for supervised
recognizer fine-tuning. Select examples from disagreement and critical-field
failures, but also randomly audit apparently confident results to detect shared
engine errors. Original/corrected GLM runs are one family; Paddle-derived runtimes
are not independent votes. Measure error correlation rather than counting tools.

Synthetic folds, blur, shadows and font variations can supplement training. Keep
synthetic derivatives in their source receipt's split and never use them as the
only acceptance set. Pin training labels, model weights and configurations; promote
only after held-out evaluation with a rollback checkpoint. Never turn a coherent
LLM answer or majority vote directly into a training label.

## Evaluation that can support design decisions

First independently review the Fortinos reference; retain its old hash and results
if labels change. The current 90.85% character / 89.81% word score is a development
measurement, not proof of general performance. Forty software tests likewise do
not substitute for a receipt corpus.

Build a local set of approximately 100–200 distinct physical receipts as an
initial evaluation collection, spanning stores, printers, lengths, lighting,
folds, refunds, discounts, weighted items and languages in scope. This size is not
a training sufficiency or statistical power guarantee. Include paired flat and
difficult photos where possible. Label only visible content for recognition
evaluation; a clear paired photo must not turn hidden ink into observable evidence
in the difficult photo. Record unreadable regions separately.

Split by physical receipt before generating crops/augmentations, and reserve
merchant/layout families and later captures. Keep all derived variants in the same
split. CORD/SROIE can guide labels and supplement experiments after checking access
and licenses, but model pretraining may already contain public benchmark examples;
our local held-out receipts remain essential.

| Measurement | Required reporting |
| --- | --- |
| Capture/correction | Missing/clipped regions, critical-digit regressions and quality by fold/blur/glare group. |
| Detection/layout | Labeled-line coverage, localization recall, reading order and correct item/price associations. |
| Recognition | Pooled CER/WER plus per-receipt distribution; consistent case/punctuation/decoration and unreadable-region policy. |
| Structured fields | Exact typed merchant/date/ID/currency/monetary values; missing and invented fields; critical-digit substitutions. |
| Basket | Item precision/recall and matched description/quantity/unit/unit-price/line-amount accuracy; deterministic matching must handle duplicate items. |
| Acceptance/review | Accuracy among automatically accepted receipts **and** acceptance coverage, review rate and reviewer correction time. Abstaining on everything must not look like success. |
| Reliability/cost | Initialization and warm inference separately; p50/p95 latency, peak RAM/VRAM, failure/truncation rates, engine calls and cache hits. |

Compute confidence intervals by physical receipt, not by treating thousands of
characters from one receipt as independent samples. Include failed/empty runs in
the denominator and report missing outputs rather than dropping difficult cases.
Choose and freeze acceptance thresholds on validation data; evaluate once on the
held-out set and do not tune against its labels. Do not auto-accept critical money
fields until precision and coverage have both been measured.

### Experiments in priority order

| Experiment | Comparison | Decision it answers |
| --- | --- | --- |
| Label review and baseline | Frozen reviewed labels; original/Paddle/GLM results re-scored | How much of the current error is recognition versus annotation? |
| Crop/warp ablation | Original vs paper vs UVDoc vs recorded paper→UVDoc chain | Does correction help digits and fields across fold groups, or erase evidence? |
| Detector versus recognizer | Labeled crops versus detected crops, with the same recognizer | Should effort go into locating lines or reading their characters? |
| Layout extraction | Legacy regex versus row/region-aware parser on identical OCR observations | Does structure improve item pairing without changing the OCR? |
| Engine diversity | Paddle + Tesseract baseline; add OpenOCR/PARSeq individually | Which additional model reduces joint errors enough to justify cost? |
| GLM coverage/routing | Whole image, current footer strategy, adaptive regions and budgeted retries | Can we retain coverage while reducing repeated whole-image inference? |
| Fusion | Deterministic candidates versus constrained local Qwen on the same evidence | Does the model improve critical fields without increasing unsupported values? |
| Learning | No mappings vs reviewed mappings; later no fine-tuning vs supervised fine-tuning | Which reviewed feedback yields measurable benefit on new receipts? |

Change one factor at a time initially. Separate OCR-only, extraction-only and
end-to-end scores. Report paired receipt-level differences and regressions rather
than selecting a winner on mean text similarity alone.

## Implementation sequence for this repository

The module names below are proposed, not existing CLI commands or files.

| Increment | Concrete changes | Completion evidence |
| --- | --- | --- |
| 1. Evidence contract and batch evaluation | Add `receipt_document.py` with capture/variant/observation/candidate contracts; adapt current `Prediction` outputs without destroying schema v1. Extend `ocr_evaluation.py` and add `receipt_benchmark.py` to load a versioned manifest, enforce splits and report fields/items/failures. | Reviewed fixtures reproduce scores; missing runs count as failures; identical physical receipts cannot cross splits; every candidate points to retained evidence. |
| 2. Layout and deterministic receipt extraction | Add `receipt_layout.py`, `receipt_extract.py` and `receipt_validation.py`; build zones/rows, decimal quantities/prices and explicit alternatives. Keep the old parser available for baseline comparison. | Clean, folded, multiline, duplicate-item, discount/refund, weighted-item and tender/change fixtures; improved pairing with no silent numeric invention. |
| 3. Budgeted recognition and correction graph | Add `receipt_recognize.py`; reuse existing adapters, retain model instances in isolated workers, cache by image/config/model hash, implement coverage checks and limited region retries. Keep exhaustive lab mode unchanged. | Measured quality/latency tradeoff; no missing-region regression; bounded retries; successful evidence survives a later engine failure. |
| 4. Human review and useful memory | Export OCR-region tasks to a local annotation tool; store append-only review events and approved merchant/product mappings. Start with local files and, when needed, Python `sqlite3` for a single-user review index. | A correction is traceable and reversible, updates only the intended mapping, and never leaks held-out receipt labels into training. Predictions and verified labels remain distinct. |
| 5. Optional Qwen resolver and later training | Add `receipt_fusion.py` with schema/evidence validation and abstention. Reuse the local LLM client after testing the chosen server's structured-output behavior. Introduce training only from reviewed, versioned snapshots. | Fusion ablation shows benefit without more invented critical fields; every emitted value has valid evidence; model promotion passes the fixed evaluation and can be rolled back. |

No external database, message broker, vector store or multi-service deployment is
needed to establish these contracts. Keep inference behind Python adapter
interfaces; optional workers can use separate environments to avoid Paddle/Torch
and OpenCV dependency conflicts. A future multi-user review service can change
storage without changing receipt evidence or evaluation semantics.

The best immediate development unit is **increment 1 plus a minimal row-aware
parser from increment 2**. It gives us an honest measure of whether later image
correction, another recognizer, or Qwen actually improves usable receipt data.
