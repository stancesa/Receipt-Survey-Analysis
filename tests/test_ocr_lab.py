import json
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image
import pytest

from app.ocr_engines import (GLMEngine, GLMReceiptEngine, OpenOCREngine, PaddleEngine, PARSeqEngine,
                             Prediction, Segment, UVDocCorrector, merge_overlapping_text)
from app.ocr_evaluation import transcript_metrics
from app.receipt_lab import run_comparison


@pytest.fixture
def photo(tmp_path):
    path = tmp_path / "receipt.png"
    Image.new("RGB", (200, 400), (20, 40, 60)).save(path)
    return path


class FakeEngine:
    model_id = "test-model"
    packages = ()

    def __init__(self, **kwargs):
        pass

    def predict(self, path):
        return Prediction("TOTAL 12.99", [Segment("12.99", 0.8, [[0, 0], [1, 0], [1, 1], [0, 1]])])


def test_metrics_preserve_price_errors_and_allow_insertions_over_one():
    assert transcript_metrics("TOTAL 12.99", "TOTAL 12.98")["character_errors"] == 1
    assert transcript_metrics("TOTAL 12.99", "TOTAL 12.98")["wer"] == 0.5
    assert transcript_metrics("A", "AAAA")["cer"] == 3
    assert transcript_metrics("A", "AAAA")["character_accuracy"] == 0
    assert transcript_metrics("TOTAL 12.99", "TOTAL 12.98")["character_accuracy"] == pytest.approx(10 / 11)
    assert transcript_metrics("Café\n12.99", "Cafe\u0301  12.99")["exact_match"]
    assert transcript_metrics("Total", "TOTAL")["cer"] > 0
    assert transcript_metrics("TOTAL", "")["cer"] == 1
    with pytest.raises(ValueError):
        transcript_metrics("\n", "invented")


def test_results_preserve_evidence_and_never_overwrite(photo, tmp_path):
    output = tmp_path / "run"
    with patch.dict("app.receipt_lab.ENGINES", {"fake": FakeEngine}):
        report = run_comparison(photo, engines=["fake", "fake"], output_dir=output,
                                truth="TOTAL 12.99")
        assert len(report["results"]) == 1
        assert report["results"][0]["metrics"]["exact_match"]
        assert report["results"][0]["segments"][0]["confidence"] == 0.8
        assert json.loads((output / "report.json").read_text()) == report
        with pytest.raises(FileExistsError):
            run_comparison(photo, engines=["fake"], output_dir=output)
    with Image.open(photo) as image:
        assert image.getpixel((0, 0)) == (20, 40, 60)


@pytest.mark.parametrize("contents", [None, b"not an image"])
def test_invalid_input_does_not_reserve_output_directory(tmp_path, contents):
    source = tmp_path / "invalid.png"
    output = tmp_path / "run"
    if contents is not None:
        source.write_bytes(contents)
    with pytest.raises(OSError):
        run_comparison(source, engines=["tesseract"], output_dir=output)
    assert not output.exists()


def test_cli_reports_generation_warnings_and_returns_failure(photo, tmp_path, capsys):
    from app.receipt_lab import main

    output = tmp_path / "run"
    with patch("sys.argv", ["receipt_lab", str(photo), "--engines", "tesseract",
                            "--output", str(output)]), patch.dict(
        "app.receipt_lab.ENGINES", {"tesseract": FakeEngine}
    ), patch.object(FakeEngine, "predict", return_value=Prediction(
        "TOTAL", warnings=["Generation reached the token limit; text may be truncated."]
    )):
        assert main() == 1
    assert "Warning: Generation reached the token limit" in capsys.readouterr().out


def test_correction_failure_retains_original_and_records_failure(photo, tmp_path):
    with patch.dict("app.receipt_lab.ENGINES", {"fake": FakeEngine}), patch(
        "app.receipt_lab.UVDocCorrector", side_effect=ImportError("install paddleocr")
    ):
        report = run_comparison(photo, engines=["fake"], output_dir=tmp_path / "run",
                                correction="uvdoc")
    assert report["status"] == "needs_review"
    assert report["correction"]["status"] == "error"
    assert list(report["variants"]) == ["original"]
    assert report["results"][0]["status"] == "ok"


def test_missing_engine_is_not_silently_dropped(photo, tmp_path):
    broken = Mock(side_effect=ImportError("missing engine"))
    broken.packages = ()
    with patch.dict("app.receipt_lab.ENGINES", {"fake": FakeEngine, "broken": broken}):
        report = run_comparison(photo, engines=["fake", "broken"], output_dir=tmp_path / "run")
    assert [r["status"] for r in report["results"]] == ["ok", "error"]
    assert report["status"] == "needs_review"


def test_original_and_corrected_are_separate_observations(photo, tmp_path):
    def correct(source, target):
        Image.new("RGB", (100, 200)).save(target)
        return {"model": "test-corrector"}

    with patch.dict("app.receipt_lab.ENGINES", {"fake": FakeEngine}), patch(
        "app.receipt_lab.UVDocCorrector"
    ) as corrector:
        corrector.return_value.correct.side_effect = correct
        report = run_comparison(photo, engines=["fake"], output_dir=tmp_path / "run",
                                correction="uvdoc")
    assert [r["variant"] for r in report["results"]] == ["original", "uvdoc"]
    assert report["variants"]["original"]["width"] == 200
    assert report["variants"]["uvdoc"]["width"] == 100
    assert report["results"][1]["coordinate_space"] == "uvdoc image pixels"


def test_exif_orientation_is_applied(photo, tmp_path):
    exif = Image.Exif()
    exif[274] = 6
    Image.new("RGB", (50, 100)).save(photo, exif=exif)
    with patch.dict("app.receipt_lab.ENGINES", {"fake": FakeEngine}):
        report = run_comparison(photo, engines=["fake"], output_dir=tmp_path / "run")
    assert report["variants"]["original"]["width"] == 100
    assert report["variants"]["original"]["height"] == 50


def test_empty_prediction_is_measured_and_marked_for_review(photo, tmp_path):
    with patch.dict("app.receipt_lab.ENGINES", {"fake": FakeEngine}), patch.object(
        FakeEngine, "predict", return_value=Prediction("")
    ):
        report = run_comparison(photo, engines=["fake"], output_dir=tmp_path / "run", truth="TOTAL")
    assert report["results"][0]["status"] == "empty"
    assert report["results"][0]["metrics"]["cer"] == 1
    assert report["status"] == "needs_review"


def test_interrupted_engine_preserves_completed_evidence(photo, tmp_path):
    class InterruptedEngine(FakeEngine):
        def predict(self, path):
            raise KeyboardInterrupt

    output = tmp_path / "run"
    with patch.dict("app.receipt_lab.ENGINES", {"fake": FakeEngine, "interrupted": InterruptedEngine}):
        with pytest.raises(KeyboardInterrupt):
            run_comparison(photo, engines=["fake", "interrupted"], output_dir=output)
    partial = json.loads((output / "report.json").read_text())
    assert partial["status"] == "running"
    assert partial["active_operation"] == "predict:interrupted:original"
    assert partial["results"][0]["text"] == "TOTAL 12.99"


def test_paddle_retains_recognition_polygons_not_unfiltered_detection_boxes(photo):
    engine = PaddleEngine.__new__(PaddleEngine)
    polygon = np.array([[1, 2], [10, 2], [10, 5], [1, 5]])
    engine.ocr = Mock()
    engine.ocr.predict.return_value = [{"rec_texts": ["TOTAL"], "rec_scores": [0.75],
                                       "rec_polys": [polygon], "dt_polys": []}]
    result = engine.predict(photo)
    assert result.segments[0].polygon == polygon.tolist()
    assert result.text == "TOTAL"


def test_paddle_disables_duplicate_correction_and_incompatible_onednn():
    factory = Mock()
    with patch.dict("sys.modules", {"paddleocr": SimpleNamespace(PaddleOCR=factory)}):
        PaddleEngine()
    options = factory.call_args.kwargs
    assert options["use_doc_unwarping"] is False
    assert options["use_doc_orientation_classify"] is False
    assert options["enable_mkldnn"] is False


def test_uvdoc_uses_corrected_bgr_image_not_visualization(photo, tmp_path):
    corrector = UVDocCorrector.__new__(UVDocCorrector)
    corrector.pipeline = Mock()
    bgr = np.zeros((20, 30, 3), dtype=np.uint8)
    bgr[:, :, 2] = 255
    corrector.pipeline.predict.return_value = [{"output_img": bgr, "angle": 90}]
    target = tmp_path / "corrected.png"
    result = corrector.correct(photo, target)
    with Image.open(target) as image:
        assert image.size == (30, 20)
        assert image.getpixel((0, 0)) == (255, 0, 0)
    assert result["angle"] == 90


def test_openocr_array_api_converts_rgb_to_bgr(photo):
    engine = OpenOCREngine.__new__(OpenOCREngine)
    engine.ocr = Mock(return_value=([[{"transcription": "Milk", "score": 0.9,
                                     "points": [[0, 0], [1, 1]]}]], [{}]))
    result = engine.predict(photo)
    assert result.text == "Milk"
    assert engine.ocr.call_args.kwargs["img_numpy"][0, 0].tolist() == [60, 40, 20]


def test_parseq_normalized_boxes_become_image_pixels(photo):
    engine = PARSeqEngine.__new__(PARSeqEngine)
    engine.ocr = Mock()
    engine.ocr.return_value.export.return_value = {"pages": [{"blocks": [{"lines": [
        {"words": [{"value": "Milk", "confidence": 0.7, "geometry": [[0.1, 0.2], [0.5, 0.3]]}]}
    ]}]}]}
    result = engine.predict(photo)
    assert result.segments[0].polygon == [[20, 80], [100, 80], [100, 120], [20, 120]]


def test_glm_excludes_prompt_and_reports_truncation(photo):
    from contextlib import nullcontext

    class Inputs(dict):
        def to(self, device):
            return self

    engine = GLMEngine.__new__(GLMEngine)
    engine.torch = SimpleNamespace(inference_mode=nullcontext)
    engine.max_new_tokens = 2
    engine.processor = Mock()
    engine.processor.apply_chat_template.return_value = Inputs(input_ids=np.array([[1, 2, 3]]))
    engine.processor.decode.return_value = "TOTAL 12.99"
    engine.model = Mock(device="cpu")
    engine.model.generate.return_value = np.array([[1, 2, 3, 4, 5]])
    prediction = engine.predict(photo)
    assert engine.processor.decode.call_args.args[0].tolist() == [4, 5]
    assert prediction.warnings
    assert prediction.segments == []


@pytest.mark.parametrize("device,dtype", [("cpu", "float32"), ("gpu:0", "auto")])
def test_glm_uses_portable_cpu_precision_without_changing_gpu_precision(device, dtype):
    model_factory, processor_factory = Mock(), Mock()
    model_factory.from_pretrained.return_value.to.return_value.eval.return_value.config = SimpleNamespace(
        _commit_hash="test-revision"
    )
    with patch.dict("sys.modules", {
        "torch": SimpleNamespace(float32="float32"),
        "transformers": SimpleNamespace(AutoProcessor=processor_factory,
                                         GlmOcrForConditionalGeneration=model_factory),
    }):
        engine = GLMEngine(device=device)
    assert model_factory.from_pretrained.call_args.kwargs["dtype"] == dtype
    assert engine.model_id.endswith("@test-revision")


def test_legacy_robust_path_redacts_text_and_does_not_write_images():
    import main

    with patch.object(main, "HAS_PREPROCESS", True), patch.object(
        main, "preprocess_receipt", return_value={"clean_for_ocr": None, "binary_final": None}
    ), patch.object(main, "ocr_robust_from_arrays", return_value="Email: buyer@example.com"), patch.object(
        main, "imwrite_any"
    ) as write_image:
        text, urls = main._ocr_with_optional_preprocess("unused.jpg", True)
    assert "buyer@example.com" not in text
    assert "[REDACTED_EMAIL]" in text
    assert urls == []
    write_image.assert_not_called()


def test_overlap_preserves_raw_characters_and_records_replaced_evidence():
    anchor = "Please retain this receipt for your records and future reference."
    whole = "HEADER\n" + anchor + "\nOld uncertain footer"
    tail = "duplicate prefix\n" + anchor.upper() + "\nNew footer $12.98"
    merged, seam = merge_overlapping_text(whole, tail)
    assert merged == "HEADER\n" + anchor + "\nNew footer $12.98"
    assert seam["matched"]
    assert "Old uncertain footer" in seam["previous_overlap_tail"]
    assert "duplicate prefix" in seam["following_overlap_prefix"]


@pytest.mark.parametrize("first,second", [
    ("TOTAL 12.99", "TOTAL 12.98"),
    ("A" * 80, "A" * 80),  # Long repeated artwork is not a word-rich anchor.
    ("Header only", "A separate footer with no shared content"),
])
def test_uncertain_overlap_never_silently_discards_evidence(first, second):
    merged, seam = merge_overlapping_text(first, second)
    assert merged == first + "\n" + second
    assert not seam["matched"]


def test_receipt_glm_reads_bottom_preserves_passes_and_warns_on_truncation(tmp_path):
    path = tmp_path / "long.png"
    Image.new("RGB", (500, 1800)).save(path)
    anchor = "Please retain this receipt for your records and future reference."
    predictions = iter([Prediction("HEADER\n" + anchor),
                        Prediction(anchor + "\nFOOTER", warnings=["Token limit"])])
    seen_sizes = []

    def predict(path):
        with Image.open(path) as image:
            seen_sizes.append(image.size)
        return next(predictions)

    engine = GLMReceiptEngine.__new__(GLMReceiptEngine)
    with patch.object(GLMEngine, "predict", side_effect=predict):
        result = engine.predict(path)
    assert seen_sizes == [(500, 1800), (500, 800)]
    assert result.metadata["tail_box"] == [0, 1000, 500, 1800]
    assert result.metadata["whole"] == "HEADER\n" + anchor
    assert result.metadata["tail"] == anchor + "\nFOOTER"
    assert result.text == "HEADER\n" + anchor + "\nFOOTER"
    assert result.warnings == ["Tail: Token limit"]
    assert engine.family == "glm"


def test_short_receipt_glm_does_not_duplicate_pass(photo):
    engine = GLMReceiptEngine.__new__(GLMReceiptEngine)
    with patch.object(GLMEngine, "predict", return_value=Prediction("TOTAL")) as predict:
        result = engine.predict(photo)
    assert predict.call_count == 1
    assert result.text == "TOTAL"
    assert result.metadata["tail_skipped"]


def test_receipt_glm_empty_tail_keeps_whole_and_flags_review(tmp_path):
    path = tmp_path / "long.png"
    Image.new("RGB", (500, 1800)).save(path)
    engine = GLMReceiptEngine.__new__(GLMReceiptEngine)
    with patch.object(GLMEngine, "predict", side_effect=[Prediction("TOTAL"), Prediction("")]):
        result = engine.predict(path)
    assert result.text == "TOTAL"
    assert result.warnings
    assert not result.metadata["seam"]["matched"]


def test_receipt_glm_failed_tail_preserves_completed_whole_pass(tmp_path):
    path = tmp_path / "long.png"
    Image.new("RGB", (500, 1800)).save(path)
    engine = GLMReceiptEngine.__new__(GLMReceiptEngine)
    with patch.object(GLMEngine, "predict", side_effect=[Prediction("TOTAL"), RuntimeError("test failure")]):
        result = engine.predict(path)
    assert result.text == "TOTAL"
    assert result.metadata["tail_error"] == "RuntimeError: test failure"
    assert result.warnings


def test_lab_forwards_receipt_glm_settings_and_records_family(photo, tmp_path):
    factory = Mock(return_value=FakeEngine())
    factory.return_value.family = "glm"
    factory.packages = ()
    with patch.dict("app.receipt_lab.ENGINES", {"glm-receipt": factory}):
        report = run_comparison(photo, engines=["glm-receipt"], output_dir=tmp_path / "run",
                                glm_revision="pinned-model", max_new_tokens=1700)
    factory.assert_called_once_with(device="cpu", revision="pinned-model", max_new_tokens=1700)
    assert report["results"][0]["engine_family"] == "glm"
