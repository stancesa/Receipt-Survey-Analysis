# Receipt intelligence audit

Audit of the current working tree on 2026-11-29 against the requested
ten-phase local receipt-intelligence specification. Existing uncommitted work
was inspected, not replaced. This is an implementation inventory, not a
security certification or an accuracy claim.

## What exists

| Area | Evidence and current capability | Gap against the request |
| --- | --- | --- |
| Entry points | [`runner.py`](../runner.py) and [`main.py`](../main.py) provide legacy analysis and survey flows. [`receipt_ocr_cli.py`](../receipt_ocr_cli.py) is a separate experimental OCR-only CLI. | No integrated archive, batch/watch mode, review UI, or HTTP service. Legacy JSON and the experimental response are different contracts. |
| FastAPI and packaging | FastAPI is listed in [`requirements.txt`](../requirements.txt); [`Dockerfile`](../Dockerfile) copies only the contents of `app/` and runs `main.py`, which it does not copy. | No FastAPI application or endpoints were found. Dependencies are not pinned and the standalone container entry point is not functional as written. |
| Schema | [`receipt_schema.py`](../app/receipt_schema.py) defines Pydantic v2 models, Decimal values, ISO checks, provenance, item locations, validation, taxes and discounts. [`tests/fixtures/receipt_response_golden.json`](../tests/fixtures/receipt_response_golden.json) is a synthetic golden response. | No `payments`, `content_regions`, or `survey_links` collections; models do not themselves establish grounding or calibrated confidence. Reference-contract compatibility needs continued golden testing. |
| SQLite | [`knowledge_base.py`](../app/knowledge_base.py) stores merchant rules and survey facts with FTS. After the baseline, [`receipt_archive.py`](../app/receipt_archive.py) added an opt-in, version-marked local archive for JSON and ordered content-addressed PNG/JPEG originals. | The archive is a foundation, not the full requested schema: no incremental migrations, OCR cache, correction history, or survey-verification/session records. The knowledge-base connection cleanup failure found in the baseline has been fixed. |
| Intake and preprocessing | [`receipt_input.py`](../app/receipt_input.py) handles image/PDF pages, EXIF and input limits; [`receipt_preprocessing.py`](../app/receipt_preprocessing.py) and [`receipt_segmentation.py`](../app/receipt_segmentation.py) provide experimental transforms and segmentation. | Dewarp, crop-completeness validation, long-receipt stitching, complete quality gates and measured per-step ablations are absent. Optional segmentation and geometry need more representative validation. |
| OCR | [`receipt_ocr.py`](../app/receipt_ocr.py) provides Tesseract and EasyOCR adapters, token geometry, tiled deduplication and line-level selection; [`receipt_pipeline.py`](../app/receipt_pipeline.py) exposes redacted OCR and review reasons. | PaddleOCR/docTR, engine-output cache, digit-aware repair and extractor-by-engine bake-off are absent. Structured fields are not parsed in this path; confidence is uncalibrated. |
| Parsing | The legacy [`receipt_parser.py`](../app/receipt_parser.py) parses some priced lines and applies basic keyword categories. | It does not provide typed content regions, French anchors, robust item geometry, reconciliation, provenance, or a two-level taxonomy. Its quantity defaults to one. |
| Evaluation | [`benchmark_receipts.py`](../benchmark_receipts.py), [`receipt_evaluation.py`](../app/receipt_evaluation.py), dataset adapters and a [label template](../benchmarks/README.md) provide initial aggregate metrics. | No reviewed 50-receipt gold set, OCR cache, CI regression gate, complete preprocessing ablation, or verified field/item accuracy baseline. Reconciliation scoring has no production checks to evaluate yet. |
| Vision | [`receipt_vision.py`](../app/receipt_vision.py) can use a configured OpenAI-compatible endpoint. | It can use hosted endpoints, prefers nonempty vision values, and does not ground values to tokens or enforce the requested evidence contract. It is not the proposed local-only adjudicator. |
| Survey links | [`ocr.py`](../app/ocr.py) and [`link_finder.py`](../app/link_finder.py) discover and rank some printed and QR URLs. | Ranking is heuristic, not verification. No recorded static/network/browser verification, SSRF protections, landing-page verdicts or survey metadata extraction exist. |
| Survey assistant | [`browser.py`](../app/browser.py) detects and fills some controls and attempts submission; [`ai_agent.py`](../app/ai_agent.py) requests generated answers. | It is not the specified human-supervised policy engine: it lacks verified handoff, dry-run, confirmation, loop controls and audit trail. It may submit and may generate unsupported opinions. Do not use it as an unattended or policy-compliant assistant. |
| Learning and privacy | Merchant facts can be entered manually; OCR output is redacted by regex in the main paths. | There is no correction-to-gold promotion loop or template versioning. Regex redaction is fallible; original images and debug artifacts can expose sensitive information. The legacy vision endpoint is not restricted to localhost. |

## Baseline and blockers

- On the existing Windows `.venv`, `python -m unittest discover -s tests -v`
  ran 49 tests: 48 passed and one errored. The knowledge-base test could not
  remove its SQLite database because connections remained open (`WinError
  32`); the test-created temporary directory was cleaned up after the run.
- The [interim benchmark](PHASE2_BENCHMARK.md) reports latency on two
  unlabeled, correlated photos only. It is not the 50-label accuracy baseline
  or a reason to consider any requested phase complete.
- After the connection fix and archive tests, the same discovery command ran
  56 tests successfully. A synthetic image also passed a real OCR-to-SQLite
  CLI round trip. These are functional checks, not a labeled accuracy benchmark.
- [`examples/legacy-output/debug_out/result.json`](../examples/legacy-output/debug_out/result.json) is an earlier legacy
  output, not ground truth or the experimental schema. Its empty basket does
  not establish that no items were purchased.
- Current behavior conflicts with the requested local-only, human-supervised
  operating rules. Until an approved implementation changes it, avoid the
  legacy full survey flow and hosted vision endpoints; use analysis-only paths
  and review outputs.
- Request consented Canadian receipts, especially difficult captures, and
  reviewed annotations; keep images and labels private. The required 50-label
  evaluation and later accuracy gates cannot be inferred from two photos.

See the [plan addendum](PLAN.md#ten-phase-request-addendum-2026-11-29)
for the requested phase order and decisions needed before implementation.
