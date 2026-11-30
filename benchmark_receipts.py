"""Compare locally available OCR configurations without exposing receipt text."""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path
from typing import Any

from app.receipt_evaluation import field_counts, item_counts, quad_iou, text_errors
from app.receipt_ocr import EasyOcrEngine, EngineUnavailable, OcrEngine, TesseractEngine
from app.receipt_pipeline import analyze_image


def _percentile(values: list[float], percentile: float) -> float:
    ordered = sorted(values)
    index = min(len(ordered) - 1, int((len(ordered) - 1) * percentile + 0.5))
    return ordered[index]


def _rate(numerator: int | float, denominator: int) -> str:
    return f"{numerator / denominator:.3f}" if denominator else "N/A"


def benchmark(samples: list[tuple[Path, dict[str, Any]]], engines: list[OcrEngine],
              *, enhance: bool, rectify: bool = False, orient: bool = False,
              deskew: bool = False) -> dict[str, Any]:
    latency: list[float] = []
    stages: dict[str, list[float]] = {}
    cer_errors = cer_length = wer_errors = wer_length = 0
    fields: dict[str, list[int]] = {}
    item_stats = [0, 0, 0]
    review_stats = [0, 0, 0]
    ious: list[float] = []
    box_missing = 0
    checks_passed = checks_run = failures = 0
    failure_reasons: dict[str, int] = {}

    def failed(reason: str) -> None:
        nonlocal failures
        failures += 1
        failure_reasons[reason] = failure_reasons.get(reason, 0) + 1

    for path, annotation in samples:
        start = time.perf_counter()
        try:
            result = analyze_image(path, engines, enhance=enhance, rectify=rectify,
                                   orient=orient, deskew=deskew)
        except EngineUnavailable:
            failed("OCR engine unavailable")
            continue
        except (OSError, ValueError, RuntimeError):
            failed("input or processing error")
            continue
        if not result.success:
            failed("no text recognized")
            continue
        # A requested ensemble is not measured as an ensemble if an engine fell back.
        if any(reason.startswith(tuple(f"{engine.name}/" for engine in engines))
               for receipt in result.receipts for reason in receipt.review_reasons):
            failed("requested engine fell back")
            continue
        latency.append((time.perf_counter() - start) * 1000)
        for stage, duration in result.processing_time_ms.items():
            stages.setdefault(stage, []).append(duration)
        # Annotation files describe one page/receipt. Multi-page matching requires labels per page.
        if len(result.receipts) != 1:
            continue
        receipt = result.receipts[0].model_dump(mode="json")
        if annotation.get("ocr_text") is not None:
            ce, cl, we, wl = text_errors(annotation["ocr_text"], receipt["ocr_text"] or "")
            cer_errors += ce
            cer_length += cl
            wer_errors += we
            wer_length += wl
        for name, expected in annotation.get("fields", {}).items():
            if name not in receipt:
                raise ValueError(f"Unknown annotated field: {name}")
            tp, fp, fn, exact = field_counts(name, expected, receipt[name])
            stats = fields.setdefault(name, [0, 0, 0, 0, 0])
            for index, value in enumerate((tp, fp, fn, int(exact), 1)):
                stats[index] += value
        if "items" in annotation:
            for index, value in enumerate(item_counts(annotation["items"], receipt["items"])):
                item_stats[index] += value
        if annotation.get("needs_review") is not None:
            expected, actual = annotation["needs_review"], receipt["needs_review"]
            review_stats[0] += int(expected and actual)
            review_stats[1] += int(not expected and actual)
            review_stats[2] += int(expected and not actual)
        for name, expected_quads in annotation.get("source_locations", {}).items():
            actual_quads = receipt["source_locations"].get(name, [])
            for index, expected_quad in enumerate(expected_quads):
                if index >= len(actual_quads):
                    box_missing += 1
                else:
                    ious.append(quad_iou(expected_quad, actual_quads[index]))
        for check in receipt["validation"]:
            if check["name"] == "total_reconciliation" and check["status"] in ("pass", "fail"):
                checks_run += 1
                checks_passed += int(check["status"] == "pass")
    return {
        "samples": len(samples), "succeeded": len(latency), "failed": failures,
        "latency": latency, "stages": stages,
        "cer_errors": cer_errors, "cer_length": cer_length,
        "wer_errors": wer_errors, "wer_length": wer_length,
        "fields": fields, "items": item_stats, "review": review_stats,
        "ious": ious, "box_missing": box_missing,
        "checks_run": checks_run, "checks_passed": checks_passed,
        "failure_reasons": failure_reasons,
        "engine_versions": {engine.name: engine.version() for engine in engines},
    }


def format_report(results: list[tuple[str, dict[str, Any] | None]]) -> str:
    lines = [
        "# Local receipt OCR benchmark",
        "",
        f"Platform: {platform.system()} {platform.machine()}; Python {platform.python_version()}.",
        "The first sample in each configuration is cold; later samples reuse the engine instance.",
        "Text is case-folded, whitespace-normalized and redacted before scoring.",
        "F1 is micro-averaged over annotated values; items match normalized description and amount.",
        "Quadrilateral IoU is reported for matched annotation indices; missing predictions are counted separately.",
        "No receipt content or filenames are included in this report.",
        "",
        "| Configuration | Success/inputs | CER | WER | Median ms | P95 ms |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, stats in results:
        if stats is None:
            lines.append(f"| {name} | unavailable | N/A | N/A | N/A | N/A |")
            continue
        times = stats["latency"]
        median = f"{statistics.median(times):.1f}" if times else "N/A"
        p95 = f"{_percentile(times, .95):.1f}" if times else "N/A"
        lines.append(
            f"| {name} | {stats['succeeded']}/{stats['samples']} | "
            f"{_rate(stats['cer_errors'], stats['cer_length'])} | "
            f"{_rate(stats['wer_errors'], stats['wer_length'])} | {median} | {p95} |"
        )
    for name, stats in results:
        if stats is None:
            continue
        lines.extend(["", f"## {name}", "",
                      f"- Failures: {stats['failed']}; CER denominator: {stats['cer_length']} characters; "
                      f"WER denominator: {stats['wer_length']} words."])
        lines.append("- Engines: " + ", ".join(
            f"{engine} {version}" for engine, version in stats["engine_versions"].items()
        ) + ".")
        for reason, count in stats["failure_reasons"].items():
            lines.append(f"- {reason}: {count}.")
        for stage, times in stats["stages"].items():
            lines.append(f"- {stage}: median {statistics.median(times):.1f} ms.")
        for field, (tp, fp, fn, exact, count) in sorted(stats["fields"].items()):
            lines.append(f"- {field}: exact {_rate(exact, count)} (n={count}); "
                         f"precision {_rate(tp, tp + fp)}, recall {_rate(tp, tp + fn)}, "
                         f"F1 {_rate(2 * tp, 2 * tp + fp + fn)}.")
        tp, fp, fn = stats["items"]
        lines.append(f"- Items: precision {_rate(tp, tp + fp)}, recall {_rate(tp, tp + fn)}, "
                     f"F1 {_rate(2 * tp, 2 * tp + fp + fn)} (TP={tp}, FP={fp}, FN={fn}).")
        tp, fp, fn = stats["review"]
        lines.append(f"- Review: precision {_rate(tp, tp + fp)}, recall {_rate(tp, tp + fn)} "
                     f"(TP={tp}, FP={fp}, FN={fn}).")
        lines.append(f"- Box IoU: {_rate(sum(stats['ious']), len(stats['ious']))} "
                     f"(matched={len(stats['ious'])}, missing={stats['box_missing']}).")
        lines.append(f"- Total reconciliation: {_rate(stats['checks_passed'], stats['checks_run'])} "
                     f"(n={stats['checks_run']}).")
    lines.extend(["", "Qwen is not implemented. Results with no ground truth are latency measurements, not accuracy.",
                  "Phase-two results are uncalibrated and require review.", ""])
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--images", nargs="+", type=Path, help="Unlabeled local images")
    source.add_argument("--labels", nargs="+", type=Path, help="Local annotation JSON files")
    parser.add_argument("--output", type=Path, help="Write an aggregate Markdown report")
    parser.add_argument("--geometry-ablations", action="store_true",
                        help="Also test perspective crop, cardinal orientation and deskew separately")
    args = parser.parse_args()
    samples = [(path, {}) for path in args.images or []]
    for label in args.labels or []:
        data = json.loads(label.read_text(encoding="utf-8"))
        if data.get("schema_version") != 1 or not data.get("image"):
            parser.error("Each annotation must have schema_version 1 and a nonempty image path")
        samples.append((label.parent / data["image"], data))
    configs = [
        ("Tesseract / grayscale", [TesseractEngine()], {"enhance": False}),
        ("Tesseract / enhanced", [TesseractEngine()], {"enhance": True}),
        ("EasyOCR / enhanced", [EasyOcrEngine()], {"enhance": True}),
        ("Ensemble / enhanced", [TesseractEngine(), EasyOcrEngine()], {"enhance": True}),
    ]
    if args.geometry_ablations:
        configs.extend([
            ("Tesseract / enhanced + perspective", [TesseractEngine()], {"enhance": True, "rectify": True}),
            ("Tesseract / enhanced + orientation", [TesseractEngine()], {"enhance": True, "orient": True}),
            ("Tesseract / enhanced + deskew", [TesseractEngine()], {"enhance": True, "deskew": True}),
        ])
    results: list[tuple[str, dict[str, Any] | None]] = []
    for name, engines, settings in configs:
        try:
            for engine in engines:
                engine.version()
        except EngineUnavailable:
            results.append((name, None))
            continue
        stats = benchmark(samples, engines, **settings)
        results.append((name, stats))
    report = format_report(results)
    if args.output:
        args.output.write_text(report, encoding="utf-8")
    else:
        print(report)
    return 0 if any(stats and stats["succeeded"] for _, stats in results) else 1


if __name__ == "__main__":
    sys.exit(main())
