# Local receipt OCR: audit and implementation plan

Status: the earlier plan was approved and its experimental phase 2 was started.
The newer ten-phase request has stricter gates and supersedes the earlier phase
numbering; see the addendum below. Its phase 1 exit has not been met. This plan
is not a claim that the requested system is already production-ready.

## Ten-phase request addendum (2026-11-29)

The [current audit](AUDIT.md) inventories the existing work. Do not discard it:
reuse the schema, benchmark helpers, adapters and OCR experiments where they
meet the new contract. The earlier five-phase plan below remains historical
context; its numbering and approvals do not establish that a phase of this
ten-phase request has passed. No large refactor starts without approval.

### Operating gates

- Follow the phases in order. Run focused and applicable regression tests and
  publish a reproducible benchmark after each phase; commit that phase only
  after its exit criteria are met. Do not start a later phase when a gate is
  blocked. Reports must say what was measured and what is unavailable.
- Phase 1 requires 50 reviewed, labeled receipts and an end-to-end baseline.
  The existing two unlabeled photos and synthetic fixtures do not satisfy it.
  The earlier Windows SQLite connection-cleanup failure was fixed during
  foundation work; it does not by itself satisfy the phase exit.
- Keep processing local; prohibit hosted model or reputation services unless
  the operating rule is explicitly changed. Optional external lookups in the
  request conflict with local-only operation and are excluded by default.
  Never log or persist full PAN-like strings; automatic redaction is fallible.
- The user selected local SQLite, retaining originals and JSON until explicit
  deletion, and requested stitched long receipts alongside the originals.
  An opt-in version-marked SQLite archive now stores ordered originals and JSON;
  stitching remains gated by Phase 1. Immutable content means no in-place edits,
  not indefinite retention. The database is unencrypted; original-image PAN
  safety depends on explicit user inspection and confirmation.
- Existing experimental Phase 2 code is prior work, not permission to bypass
  the new Phase 1 gate. Preserve the legacy flow but do not describe it as a
  safe human-supervised assistant; it can submit and generate unsupported
  answers. Avoid running it until the policy controls are implemented.

### Ordered scope and exits

1. **Foundation, schema and evaluation:** extend the reference-compatible
   Decimal contract with payments, content regions and survey links; add
   migrated archive tables, a privacy-safe cache, gold labels, SROIE/CORD
   adapters, requested metrics and a frozen-fixture CI gate. Exit: green tests
   and a reproducible end-to-end baseline on 50 reviewed receipts.
2. **Quality and preprocessing:** actionable quality gate, tracked transforms,
   segmentation, perspective, orientation, deskew, dewarp, shadows and
   scaling; HEIC/PDF/multiple and long receipts; synthetic degradations.
   Exit: measured per-operation OCR ablations with reported failures.
3. **OCR bake-off:** Tesseract, EasyOCR, PaddleOCR and docTR adapters; cached
   engine/variant results; line alignment and auditable, reconciliation-backed
   OCR-confusion repairs. Exit: data-selected default and CPU fallback, with
   accuracy, latency and RAM reported per engine/variant/extractor.
4. **Structure and content regions:** grounded EN/FR region and column
   extraction for items, quantities, weights, modifiers, deposits, fees,
   coupons, returns, taxes and tender. Exit: gold-set line-item F1 and
   reconciliation baselines.
5. **Local Qwen adjudication:** hardware-aware local model tier, constrained
   output, evidence verification, bounded retry, image cross-checking and
   calibration. Exit: rules-vs-Qwen A/B and measured hallucination rate.
6. **Itemized archive:** detailed item/region provenance, two-level product
   taxonomy, merchant lexicon and local-only UPC cache, plus exports and
   spending queries. Check taxonomy licensing before use. Exit: gold-set name
   and category accuracy plus the requested exports and queries.
7. **Survey discovery and headless verification:** extract printed and coded
   links and invitation metadata; record static, network and isolated Chromium
   evidence and explicit verdicts. Enforce HTTPS and SSRF controls across
   redirects and browser requests, block downloads/permissions, and never
   auto-continue suspicious pages. Exit: labeled link precision/recall and
   local fixtures covering real-like, expired, phishing-like and redirect cases.
8. **Merchant learning:** versioned layout fingerprints, reviewed corrections,
   lexicons and promotion gates, with held-out evaluation and rollback. Exit:
   measured merchant improvement without regression on other receipts.
9. **Human-supervised survey assistant:** local mock surveys first, supported
   question models, receipt/profile-grounded answers, explicit approval and
   handoff, dry-run, loop/validation controls and auditable session history.
   No fabricated experience, CAPTCHA solving, stealth or multi-account tricks.
   Exit: agreed mock completion target, zero submissions bypassing policy,
   and tested CAPTCHA/login handoff.
10. **Productization:** local CLI/batch/watch, FastAPI, review UI, queue,
    configuration, observability, packaging, backup/export and a dedicated
    security review. Exit: documented setup, tests, benchmark and known limits.

### Decisions and inputs

- Supply or identify at least 50 consented Canadian receipt images and reviewed
  labels, including the worst captures. Keep private data out of Git and reports.
- Foundation work is approved. The selected retention policy is until explicit
  deletion; account separately for backups, journals and filesystem snapshots.
- Agree numeric targets and denominators for accuracy, reconciliation,
  hallucination, survey-link precision/recall, mock completion, latency and
  resource use before the relevant exit gates. Do not invent targets or scores.
- Confirm target hardware, languages, storage/export locations and the
  reference JSON compatibility requirements, including Decimal serialization.

### Phase 2 interim progress

The experimental local path now has Pydantic response models, tracked image
transforms, Tesseract/EasyOCR adapters, line selection, an evaluation harness
and a synthetic golden response. A two-engine smoke test and an unlabeled
latency comparison were run; see [the interim report](PHASE2_BENCHMARK.md).
Optional cardinal orientation, deskew, perspective and simple multi-receipt
segmentation are experimental, not accuracy-validated. Dewarp, complete
per-step ablation, comprehensive fixture coverage and labeled accuracy
evaluation remain open. Phase 2 has not passed its acceptance gate.

## Contract and decisions needed

- The reference JSON was provided with approval. Preserve its top-level keys,
  receipt keys, item keys (including `unitPrice`), nested source-location
  quadrilaterals, and nullable values. The approved plan proposes decimal
  strings instead of JSON numeric money to avoid binary rounding; clients
  expecting numeric values will need to accommodate this representation.
- Confirm a representative, consented labeled corpus and the target deployment
  hardware, operating systems, languages, and acceptable latency. Existing
  examples are too few to set defensible accuracy, calibration, or latency
  targets. Record agreed numeric acceptance criteria before declaring any
  configuration production-ready.
- Confirm retention and deletion policy for OCR text and intermediate artifacts,
  including whether redacted debug images may be persisted. Images themselves
  may contain full card numbers, including numbers OCR fails to detect.
- Define the original-image coordinate frame: proposed default is the encoded
  raster before EXIF orientation, with page index for PDFs and pixel coordinates
  of a reproducibly rendered page. Confirm PDF rendering DPI and the precise
  interpretation against the reference contract.

## Audit of the current repository

The existing application is a receipt-to-survey CLI, not a structured receipt
API. It has reusable components, but its extraction output and geometry are not
compatible with the requested contract.

| Area | Existing implementation | Reuse or change |
| --- | --- | --- |
| Entry points | `runner.py` and `main.py` expose single-image analysis and a separate Playwright survey flow. The CLI defaults to the full survey flow. | Keep the legacy flow working; add a separate local receipt API and batch/single-file CLI with an explicit compatibility boundary. Do not make extraction trigger a browser or external survey. |
| FastAPI | FastAPI, Uvicorn, and multipart are listed in `requirements.txt`, but no FastAPI app or endpoint exists in tracked Python code. | Create an endpoint; there is no existing API implementation to preserve. |
| SQLite | `app/knowledge_base.py` stores user-confirmed merchant rules and survey facts with SQLite/FTS. It does not store receipt processing results. | Keep the knowledge base separate; use SQLite patterns where appropriate for a new versioned receipt-results store. Close connections explicitly; the current context-manager usage does not close them. |
| Preprocessing | `app/preprocess.py` supplies contour-based single-receipt cropping, perspective warp, small-angle rotation, illumination recovery, CLAHE, denoise, binarization and QR decoding. `app/receipt_intake.py` supplies variants and image-quality heuristics. | Reuse and test useful image operations, but replace orchestration with transform-aware, independently measurable stages. The current pipeline drops its affine and homography matrices and does not provide inverse geometry, multi-receipt segmentation, dewarp, or reliable cardinal orientation detection. |
| OCR | The default intake uses Tesseract `image_to_data` across variants and PSMs, selecting one heuristic-scored candidate. It retains text/confidence only, joins tokens with spaces, and discards boxes and line grouping. `app/ocr_strong.py` is another Tesseract path, not the default ensemble. | Replace selection with injectable Tesseract and EasyOCR adapters, token/line geometry, tiled-coordinate handling and spatial voting. Existing preprocessing and Tesseract calls are starting points, not a two-engine ensemble. |
| Parsing and types | `app/ocr.py` extracts a few regex fields; `app/receipt_parser.py` splits lines for basket items; `app/schema.py` uses survey-oriented dataclasses and float prices. The default intake's space-joined text undermines line parsing. | Add a separate Pydantic receipt contract and grounded parser using Decimal. Preserve survey dataclasses through an explicit legacy adapter rather than silently changing survey behavior. |
| Vision | `app/receipt_vision.py` sends an image and OCR text to a configurable OpenAI-compatible endpoint, asks for a JSON object and currently prefers nonempty vision values even on conflicts. Evidence and schema enforcement are absent. `app/llm_client.py` also permits hosted endpoints. | Reuse the local-client integration idea only; implement a local-only, schema-constrained adjudicator with evidence verification and explicit fallback. Avoid the existing unconditional vision precedence. |
| Privacy | `app/utils.py` has regex redaction; both default intake and fast OCR apply it to returned text, but other OCR paths, image bytes, outputs and logs need a unified boundary. The vision client may send the original image to a hosted endpoint. | Enforce privacy at every output, logging, persistence and model boundary; restrict the new pipeline to verified local endpoints. Treat detection as fallible, and never assume OCR-based masking guarantees image sanitization. |
| Evaluation | `docs/OCR_BENCHMARK.md` records two photographs and historical Tesseract word-confidence observations, not ground-truth accuracy. Tests include `unittest` cases and a print-only link-ranking script; there is no labeled evaluation harness. | Keep existing fixtures/tests, add reviewed labels and reproducible metrics before tuning. Historical engine confidence is not calibrated field accuracy. |
| Packaging | Dependencies are unpinned; the Dockerfile installs Tesseract but copies only `app/` to `/app` and runs `main.py`, which is not copied. Compose bind-mounts the checkout. | Replace packaging with a reproducible, functional local service image and documented native setup after dependencies and runtime requirements are selected. |

### Baseline observed during audit

`python -m unittest discover -s tests -v` using the existing `.venv` ran 13
tests: 11 passed and 2 errored. The QR test could not import the declared but
missing `qrcode` dependency; the knowledge-base test hit Windows
`PermissionError` while deleting a temporary SQLite database, with unclosed
connection warnings. The link-ranking file prints during discovery but contains
no collected test. Tesseract's installation test passed in this environment.
No labeled accuracy or latency benchmark was run; do not treat historical
confidence figures as benchmark scores.

The historical `fortinos-results.json` was retained under
`examples/legacy-output/`; its contents were not changed during organization.
Existing receipt images and outputs can contain sensitive data: do not copy them
into reports, logs, or new public fixtures without review.

## Proposed architecture and invariants

Pipeline stages exchange typed, versioned data rather than strings. Each document
contains page/receipt identity; each token has a stable ID, text, engine,
variant, engine confidence and quad. Candidates and final values retain
provenance and evidence references. Values may be null when unsupported;
disagreements, errors, skipped checks and ungrounded values remain visible.

1. **Ingest** JPG/PNG, HEIC and PDF pages with explicit input limits, EXIF
   handling and documented PDF rasterization. Detect multiple receipts without
   silently losing content; report uncertainty when segmentation fails.
2. **Preprocess** with optional, independently toggled operations. Preserve
   original-to-variant geometry including EXIF, page rasterization, crop,
   rotation, perspective, resizing and tile offsets. Nonlinear dewarp requires
   a retained inverse displacement map, not just a homography; disable or flag
   it if reliable inverse mapping is unavailable. Test round trips and clipped
   coordinates, and retain quality measurements.
3. **OCR** through injectable adapters. Tesseract uses word-level
   `image_to_data`; EasyOCR returns its word/region geometry. Map all boxes
   back to original coordinates, deduplicate overlapping tiles, reconstruct
   lines and spatially align/vote across engines and variants. Preserve
   dissenting readings and do not concatenate competing outputs.
4. **Parse** regions and columns using multilingual-aware anchors and tokens.
   Generate evidence-bearing candidates for merchant, date/time, items,
   Canadian/US/EU taxes, totals, payment, modifiers, discounts and refunds.
   Parse monetary values from decimal strings into `Decimal`; never use floats
   for money. Unknown currency/date interpretations stay ambiguous, not guessed.
5. **Adjudicate** optionally with configurable local Qwen VLM using image,
   OCR and candidates; require a validated JSON schema and evidence for each
   returned value. Verify evidence independently. Ungrounded suggestions cannot
   raise confidence and trigger review. If unavailable, support configured
   local text-only Qwen or OCR-only operation with explicit diagnostics.
6. **Validate and ground** with digit-aware matching to token IDs or verified
   image regions, retaining original-image quads for fields and line items.
   Check applicable arithmetic, date/time, locale and payment plausibility;
   distinguish pass, fail and not-applicable/insufficient evidence. Auto-repair
   only when a bounded OCR-confusion alternative is uniquely supported by
   evidence and reconciliation; record original, replacement and reason.
   Optional targeted re-OCR uses original-image crops and tracked coordinates.
7. **Confidence and routing** derive features from agreement, image quality,
   validation and grounding. Fit and evaluate calibration on held-out reviewed
   labels; report reliability/Brier or equivalent alongside discrimination.
   Until enough data exists, mark scores uncalibrated rather than represent
   heuristics or raw engine confidence as calibrated probabilities. Apply a
   configurable review threshold and explicit reasons.

The Pydantic wire contract will preserve all supplied base keys and add the
requested metadata, tax, discount, item and review fields. Decimal money will
serialize as decimal strings to avoid binary rounding; agree compatibility with
the supplied reference. Dates and country/currency codes use ISO formats.
Specify quad corner order, null/missing behavior, page association, and
per-item field paths in the schema and golden files.

## Evaluation design (build early)

- Provide a versioned annotation format and blank labeling template, with local
  ignored storage for the user's images and reviewed truth. Include transcription,
  field values, item matching, tax/total values, original-frame quads and
  reviewer-defined review-needed labels. Avoid committing private receipts.
- Add SROIE and CORD import adapters with documented format/license and dataset
  limitations; do not redistribute datasets. Track unsupported fields explicitly.
- Split by receipt/merchant and capture session where possible to avoid leakage
  from alternate photographs of the same receipt. Keep calibration and final
  evaluation separate; disclose small sample counts and uncertainty.
- Measure CER/WER with declared text normalization; field exact match and
  precision/recall/F1 with declared normalization and item matching; arithmetic
  reconciliation; matched-field quad IoU; review precision/recall against
  human labels; and per-stage/end-to-end latency. Show denominators, skipped
  checks, failures and unsupported/missing fields, not just averages.
- Benchmark Tesseract only, EasyOCR only, ensemble, ensemble plus Qwen, and
  preprocessing ablations on the same inputs. Report configuration, versions,
  hardware, cold/warm conditions and median/tail latency; choose defaults from
  measured held-out results rather than confidence or assumptions. Missing
  engines/models are reported as unavailable, not fabricated scores.

## Phases and acceptance gates

**1. Audit and plan (completed).** Document the real implementation, baseline,
risks, and decisions. Commit the plan and obtain approval and the reference JSON
before starting larger changes.

**2. Schema, preprocessing, OCR ensemble and evaluation.** Establish the
approved contract and golden schema test; implement ingestion, tracked
transforms, quality metrics, engine adapters and spatial merge. Build the
labeling template, public-dataset adapters, benchmark CLI and initial report
first enough to compare the existing path and new variants on the same labels.
Test rotation, perspective, tile offsets, dewarp inverse mapping, multiple
receipts, missing dependencies and end-to-end OCR. Report measured baseline and
phase results with dataset size and latency; where labels/models are missing,
explicitly mark metrics unavailable. Commit phase 2 after its gate passes.

**3. Parsing and validators.** Implement grounded, Decimal-based structured
extraction; multilingual and Canadian formats; modifiers, weight pricing,
refunds and reconciliation with recorded, evidence-backed repairs. Add focused
fixtures and tests for ambiguities, missing values, arithmetic and geometry.
Benchmark field accuracy and reconciliation against phase 2; commit.

**4. Qwen adjudication.** Add local VLM and text-only adapters, schema checking,
evidence verification, disagreement handling and fail-safe degradation.
Test invalid JSON, missing/invalid evidence and unavailable models. Benchmark
ensemble with and without Qwen, including latency and grounding; commit.

**5. Calibration, interfaces and operations.** Train/validate calibration on
adequate held-out labels; implement review routing, FastAPI, CLI, SQLite cache,
privacy-safe debug artifacts, visual review utility, versioned config and
structured logging. Complete reproducible pinned dependencies, Docker and
README setup, model downloads, known failure modes and next improvements.
Run golden, integration, privacy and end-to-end tests, report all benchmark
metrics and limitations, and commit. Insufficient calibration data remains an
explicit release blocker, not a reason to invent probabilities.

After each implementation phase run its focused tests and benchmark, publish
results and unavailable cases in the report, and make a phase-specific commit.
Benchmark reports must not include receipt contents or personal information.

## Persistence, privacy and failure handling

- Store result JSON and sanitized OCR/token records separately from the existing
  knowledge base. Include schema/pipeline/config/model versions and input hash
  in cache identity; invalidate on meaningful changes. Persist failure status,
  stage timings and versioned metadata, and use transactions and explicit
  migrations. Hashes and local files are still sensitive.
- Never persist or log full PAN-like text. Redact across token boundaries
  before any text serialization, logging or storage; prevent raw engine output
  and exception payloads from bypassing the boundary. Unit-test formats,
  separators, masking, cross-token cases and failure paths. Keep unredacted OCR
  only transiently in memory when necessary for processing.
- Do not persist original images by default. Debug/intermediate images may
  contain visible PANs even after OCR redaction. Default them off; do not
  persist an image unless a privacy-safe policy and fail-closed redaction have
  been approved and validated. Preserve provenance without storing unsafe pixels.
  Provide local deletion/retention controls and document residual OCR misses.
- The new pipeline rejects nonlocal model endpoints by default and does not
  contact hosted APIs. Model/weight downloads are explicit setup operations.
  Protect uploaded files, restrict exposure to local interfaces, set input and
  resource limits, and avoid sending sensitive payloads in errors or telemetry.
- Missing binaries, weights, GPU, PDF/HEIC support or models produce explicit
  per-stage errors or documented fallback diagnostics, never success-shaped
  empty output. Keep the existing survey workflow isolated and unchanged unless
  an approved integration requires otherwise.
