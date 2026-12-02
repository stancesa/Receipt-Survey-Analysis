"""Compare locally available OCR configurations without exposing receipt text."""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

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


def _survey_urls_match(reference: str, actual: str) -> bool:
    has_scheme = "://" in reference
    expected = urlsplit(reference if has_scheme else "https://" + reference)
    observed = urlsplit(actual)
    return bool(expected.hostname and observed.hostname
                and (not has_scheme or expected.scheme == observed.scheme)
                and expected.netloc.lower() == observed.netloc.lower()
                and (expected.path or "/") == (observed.path or "/")
                and expected.query == observed.query and expected.fragment == observed.fragment)


def benchmark_runner(samples: list[tuple[Path, dict[str, Any]]], *, vision: bool = False,
                     vision_detail: bool = False, score_text: bool = False,
                     vision_transcribe: bool = False) -> dict[str, Any]:
    """Measure reviewed fields against the existing analysis CLI."""
    from main import analyze_only

    fields: dict[str, list[int]] = {}
    items = [0, 0, 0]
    item_samples = 0
    partial_samples = 0
    text_counts = [0, 0, 0, 0]
    vision_text_counts = [0, 0, 0, 0]
    text_samples = 0

    class QuietLogger:
        def info(self, _: str) -> None:
            pass

    for path, annotation in samples:
        expected = annotation.get("fields")
        if not isinstance(expected, dict):
            raise ValueError("Each runner annotation must contain a fields object")
        with contextlib.redirect_stdout(io.StringIO()):
            result = analyze_only(str(path), use_vision=vision, use_vision_detail=vision_detail,
                                  use_vision_transcription=vision_transcribe,
                                  include_ocr_text=score_text,
                                  logger=QuietLogger())
        if vision and any(str(w).startswith("Vision analysis failed;") for w in result["recognition_warnings"]):
            raise RuntimeError("Vision analysis failed; check the local model and endpoint")
        if vision_detail and any(str(w).startswith("Detailed vision failed;")
                                 for w in result["recognition_warnings"]):
            raise RuntimeError("Detailed vision failed; check the local model and endpoint")
        if vision_transcribe and any(str(w).startswith("Local vision transcription failed:")
                                     for w in result["recognition_warnings"]):
            raise RuntimeError("Local vision transcription failed; check the local model and endpoint")
        if vision_detail and any("Detailed vision returned incomplete tile responses" in str(w)
                                 for w in result["recognition_warnings"]):
            partial_samples += 1
        reference_text = annotation.get("ocr_text")
        if score_text and reference_text is not None:
            if not isinstance(reference_text, str) or not isinstance(result.get("ocr_text"), str):
                raise ValueError("Reviewed and predicted OCR text must be strings")
            for index, count in enumerate(text_errors(reference_text, result["ocr_text"])):
                text_counts[index] += count
            if vision_transcribe:
                vision_text = result.get("vision_transcription")
                if not isinstance(vision_text, str):
                    raise ValueError("Predicted vision transcription must be a string")
                for index, count in enumerate(text_errors(reference_text, vision_text)):
                    vision_text_counts[index] += count
            text_samples += 1

        candidates = result["identifier_candidates"]
        for label, output in (
            ("merchant_name", "merchant"), ("date_printed", "date"),
            ("total", "total"), ("survey_url", "best_url"),
            ("store_id", "store_id"), ("receipt_id", "receipt_id"),
            ("transaction_id", "transaction_id"), ("register_id", "register_id"),
            ("terminal_id", "terminal_id"),
        ):
            reference = expected.get(label)
            if reference is None or reference == "[REDACTED]":
                continue
            actual = result.get(output)
            if output.endswith("_id") and output != "transaction_id":
                values = {candidate["value"] for candidate in candidates if candidate["type"] == output}
                actual = next(iter(values)) if len(values) == 1 else None
            if label == "survey_url":
                exact = _survey_urls_match(str(reference), str(actual)) if actual else False
            else:
                exact = field_counts(label, reference, actual if actual != "" else None)[3]
            if label == "date_printed" and not exact and expected.get("date") is not None:
                exact = field_counts("date", expected["date"], actual if actual != "" else None)[3]
            stats = fields.setdefault(label, [0, 0])
            stats[0] += int(exact)
            stats[1] += 1
            if label == "survey_url" and vision_detail:
                candidate_stats = fields.setdefault("survey_url_in_vision_candidates", [0, 0])
                candidate_stats[0] += int(any(_survey_urls_match(str(reference), url)
                                              for url in result["vision_url_candidates"]))
                candidate_stats[1] += 1

        reference_items = expected.get("items")
        if reference_items is not None:
            if not isinstance(reference_items, list):
                raise ValueError("Annotated items must be an array")
            ground_truth = []
            for item in reference_items:
                if (not isinstance(item, dict) or not item.get("printed_name")
                        or item.get("line_total") is None):
                    raise ValueError("Each annotated item needs a reviewed printed_name and line_total")
                ground_truth.append({"description": item["printed_name"], "amount": item["line_total"]})
            prediction = [{"description": item["name"], "amount": item["price"]}
                          for item in result["basket"]]
            for index, count in enumerate(item_counts(ground_truth, prediction)):
                items[index] += count
            item_samples += 1
    return {"samples": len(samples), "fields": fields, "items": items, "item_samples": item_samples,
            "partial_samples": partial_samples, "text_counts": text_counts, "text_samples": text_samples,
            "text_scored": score_text, "vision_text_counts": vision_text_counts,
            "vision_transcribe": vision_transcribe}


def format_runner_report(stats: dict[str, Any], *, vision: bool, vision_detail: bool = False) -> str:
    mode = "OCR + local detailed vision" if vision_detail else "OCR + local vision" if vision else "OCR only"
    if stats["vision_transcribe"]:
        mode = "OCR + local vision transcription" if not vision else mode + " + local vision transcription"
    lines = [
        "# Runner analysis benchmark",
        "",
        f"Mode: {mode}; samples: {stats['samples']}.",
        "Only supported, non-null reviewed fields are scored; null and redacted identifiers are not scored.",
        "No receipt content or filenames are included in this report.",
        "",
    ]
    for name, (correct, count) in sorted(stats["fields"].items()):
        lines.append(f"- {name}: exact {_rate(correct, count)} ({correct}/{count}).")
    if vision_detail:
        lines.append(f"- Incomplete tile responses: {stats['partial_samples']} receipt(s).")
    if stats["text_scored"]:
        ce, cl, we, wl = stats["text_counts"]
        lines.append(f"- Tesseract OCR text: CER {_rate(ce, cl)}, WER {_rate(we, wl)} "
                     f"(labeled receipts={stats['text_samples']}). Vision does not change this text.")
        if stats["vision_transcribe"]:
            ce, cl, we, wl = stats["vision_text_counts"]
            lines.append(f"- Unverified local vision transcription: CER {_rate(ce, cl)}, "
                         f"WER {_rate(we, wl)} (labeled receipts={stats['text_samples']}).")
    tp, fp, fn = stats["items"]
    lines.append(f"- Items: precision {_rate(tp, tp + fp)}, recall {_rate(tp, tp + fn)}, "
                 f"F1 {_rate(2 * tp, 2 * tp + fp + fn)} "
                 f"(TP={tp}, FP={fp}, FN={fn}; labeled receipts={stats['item_samples']}).")
    lines.extend(["", "Results are not representative without a diverse reviewed corpus.", ""])
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--images", nargs="+", type=Path, help="Unlabeled local images")
    source.add_argument("--labels", nargs="+", type=Path, help="Local annotation JSON files")
    parser.add_argument("--output", type=Path, help="Write an aggregate Markdown report")
    parser.add_argument("--geometry-ablations", action="store_true",
                        help="Also test perspective crop, cardinal orientation and deskew separately")
    parser.add_argument("--runner-analysis", action="store_true",
                        help="Benchmark runner.py analysis against reviewed transcription fields")
    parser.add_argument("--vision", action="store_true",
                        help="Include local Ollama vision with --runner-analysis")
    parser.add_argument("--vision-detail", action="store_true",
                        help="Include detailed local vision with --runner-analysis --vision")
    parser.add_argument("--runner-text", action="store_true",
                        help="Also score runner Tesseract text against reviewed OCR text")
    parser.add_argument("--vision-transcribe", action="store_true",
                        help="Also score a local Ollama transcription (requires --runner-analysis --runner-text)")
    parser.add_argument("--image-root", type=Path,
                        help="Base for image paths in runner labels (default: current directory)")
    args = parser.parse_args()
    if args.vision_detail and (not args.runner_analysis or not args.vision):
        parser.error("--vision-detail requires --runner-analysis and --vision")
    if args.runner_text and not args.runner_analysis:
        parser.error("--runner-text requires --runner-analysis")
    if args.vision_transcribe and (not args.runner_analysis or not args.runner_text):
        parser.error("--vision-transcribe requires --runner-analysis and --runner-text")
    if args.runner_analysis:
        if not args.labels or args.geometry_ablations:
            parser.error("--runner-analysis requires --labels and cannot use --geometry-ablations")
        if args.vision or args.vision_transcribe:
            base_url = os.getenv("LLM_BASE_URL", "")
            try:
                endpoint = urlsplit(base_url)
                local_ollama = (endpoint.scheme == "http" and endpoint.hostname in ("localhost", "127.0.0.1", "::1")
                                and endpoint.port == 11434 and not endpoint.username and not endpoint.password)
            except ValueError:
                local_ollama = False
            if not local_ollama:
                parser.error("Vision benchmarking requires LLM_BASE_URL to point to local Ollama on port 11434")
        samples = []
        for label in args.labels:
            data = json.loads(label.read_text(encoding="utf-8"))
            if data.get("schema_version") != 1 or not data.get("image"):
                parser.error("Each annotation must have schema_version 1 and a nonempty image path")
            samples.append(((args.image_root or Path.cwd()) / data["image"], data))
        report = format_runner_report(
            benchmark_runner(samples, vision=args.vision, vision_detail=args.vision_detail,
                             score_text=args.runner_text, vision_transcribe=args.vision_transcribe),
            vision=args.vision, vision_detail=args.vision_detail,
        )
        if args.output:
            args.output.write_text(report, encoding="utf-8")
        else:
            print(report)
        return 0
    if args.vision or args.image_root:
        parser.error("--vision and --image-root require --runner-analysis")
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
