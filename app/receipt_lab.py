"""Compare local OCR engines and image correction outside the survey workflow.

Run: python -m app.receipt_lab IMAGE --engines tesseract paddle --correction uvdoc
Reports and image variants contain unredacted evidence for local evaluation.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import time
import uuid

from PIL import Image, ImageOps

from app.ocr_engines import ENGINES, UVDocCorrector, package_versions
from app.ocr_evaluation import transcript_metrics
from app.receipt_image import PaperCorrector


def sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _save_report(output_dir: Path, report: dict) -> None:
    temporary = output_dir / "report.json.tmp"
    temporary.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temporary.replace(output_dir / "report.json")


def run_comparison(image_path: Path, *, engines: list[str], output_dir: Path,
                   correction: str = "none", device: str = "cpu",
                   truth: str | None = None, glm_revision: str = "main",
                   max_new_tokens: int = 4096) -> dict:
    image_path, output_dir = Path(image_path), Path(output_dir)
    if not engines or any(name not in ENGINES for name in engines):
        raise ValueError("Select at least one supported OCR engine")
    if correction not in ("none", "uvdoc", "paper"):
        raise ValueError("Supported correction options: none, uvdoc, paper")
    if max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be positive")
    if truth is not None:
        transcript_metrics(truth, "")  # Reject empty labels before loading models.
    # Decode first so a missing/corrupt input does not reserve an output directory.
    with Image.open(image_path) as source:
        normalized = ImageOps.exif_transpose(source).convert("RGB")
    # Each report owns its directory; never overwrite photos or previous evidence.
    try:
        output_dir.mkdir(parents=True, exist_ok=False)
        original = output_dir / "original.png"
        normalized.save(original)
    finally:
        normalized.close()
    variants = {"original": original}
    report = {
        "schema_version": 1, "created_at": datetime.now(timezone.utc).isoformat(),
        "source_name": image_path.name, "source_sha256": sha256(image_path),
        "python": platform.python_version(), "device": device,
        "requested_engines": list(dict.fromkeys(engines)),
        "correction": {"requested": correction, "status": "disabled"},
        "variants": {}, "results": [], "status": "running",
        "warnings": ["Unredacted local evidence; do not commit reports or receipt images.",
                     "Engine scores are not calibrated against each other.",
                     "Variants and multiple passes of one engine family are not independent votes."],
    }
    if truth is not None:
        report["evaluation"] = {"normalization": "Unicode NFC and collapsed whitespace; case-sensitive",
                                "truth_sha256": hashlib.sha256(truth.encode("utf-8")).hexdigest()}
    if correction != "none":
        report["active_operation"] = f"correct:{correction}"
        _save_report(output_dir, report)
        started = time.perf_counter()
        try:
            corrected = output_dir / f"{correction}.png"
            corrector = UVDocCorrector(device=device) if correction == "uvdoc" else PaperCorrector()
            metadata = corrector.correct(original, corrected)
            variants[correction] = corrected
            report["correction"].update(metadata, status="ok")
        except Exception as exc:
            report["correction"].update(status="error", error=f"{type(exc).__name__}: {exc}")
            report["warnings"].append(f"{correction} correction failed; only the original image was recognized.")
        report["correction"]["elapsed_seconds"] = time.perf_counter() - started

    for variant, path in variants.items():
        with Image.open(path) as image:
            report["variants"][variant] = {"file": path.name, "sha256": sha256(path),
                                            "width": image.width, "height": image.height}

    for name in dict.fromkeys(engines):
        engine_type = ENGINES[name]
        report["active_operation"] = f"initialize:{name}"
        _save_report(output_dir, report)
        started = time.perf_counter()
        try:
            options = {"device": device}
            if name in ("glm", "glm-receipt"):
                options.update(revision=glm_revision, max_new_tokens=max_new_tokens)
            engine = engine_type(**options)
        except Exception as exc:
            for variant in variants:
                report["results"].append({"engine": name, "variant": variant, "status": "error",
                                          "error": f"{type(exc).__name__}: {exc}",
                                          "packages": package_versions(*engine_type.packages)})
            continue
        initialization_seconds = time.perf_counter() - started
        for variant, path in variants.items():
            report["active_operation"] = f"predict:{name}:{variant}"
            _save_report(output_dir, report)
            result = {"engine": name, "variant": variant, "model": engine.model_id,
                      "engine_family": getattr(engine, "family", name),
                      "packages": package_versions(*engine_type.packages),
                      "initialization_seconds": initialization_seconds,
                      "coordinate_space": f"{variant} image pixels"}
            started = time.perf_counter()
            try:
                prediction = engine.predict(path)
                result.update(asdict(prediction))
                result["status"] = "ok" if prediction.text.strip() else "empty"
                if truth is not None:
                    result["metrics"] = transcript_metrics(truth, prediction.text)
            except Exception as exc:
                result.update(status="error", error=f"{type(exc).__name__}: {exc}")
            result["elapsed_seconds"] = time.perf_counter() - started
            report["results"].append(result)
            _save_report(output_dir, report)
        del engine

    report.pop("active_operation", None)
    report["status"] = "ok"
    if report["correction"]["status"] == "error" or any(
        r["status"] != "ok" or r.get("warnings") for r in report["results"]
    ):
        report["status"] = "needs_review"
    _save_report(output_dir, report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--engines", nargs="+", choices=ENGINES, default=["tesseract"])
    parser.add_argument("--correction", choices=["none", "uvdoc", "paper"], default="none")
    parser.add_argument("--device", choices=["cpu", "gpu:0"], default="cpu")
    parser.add_argument("--output", type=Path, help="New directory for unredacted local artifacts")
    parser.add_argument("--truth", type=Path, help="Human-reviewed UTF-8 transcript of this receipt")
    parser.add_argument("--glm-revision", default="main", help="HF model revision; pin a commit for benchmarks")
    parser.add_argument("--max-new-tokens", type=int, default=4096)
    args = parser.parse_args()
    output = args.output or Path("ocr_runs") / (datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:8])
    try:
        report = run_comparison(
            args.image, engines=args.engines, output_dir=output,
            correction=args.correction, device=args.device,
            truth=args.truth.read_text(encoding="utf-8") if args.truth else None,
            glm_revision=args.glm_revision, max_new_tokens=args.max_new_tokens,
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    for result in report["results"]:
        metric = result.get("metrics", {})
        suffix = (f" character_accuracy={metric['character_accuracy']:.1%}"
                  f" word_accuracy={metric['word_accuracy']:.1%}"
                  f" CER={metric['cer']:.3f} WER={metric['wer']:.3f}") if metric else ""
        print(f"{result['engine']}/{result['variant']}: {result['status']}{suffix}")
        if result.get("error"):
            print(f"  {result['error']}")
        for warning in result.get("warnings", []):
            print(f"  Warning: {warning}")
    if report["correction"]["status"] == "error":
        print(f"Correction error: {report['correction']['error']}")
    print(f"Report: {output / 'report.json'}")
    return 0 if report["status"] == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
