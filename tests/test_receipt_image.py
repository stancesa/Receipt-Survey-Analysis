import numpy as np
from PIL import Image, ImageDraw
import pytest

from app.receipt_image import PaperCorrector
from app.receipt_lab import run_comparison
from app.ocr_engines import Prediction
from unittest.mock import patch


def test_paper_crop_preserves_printed_pixels_and_records_origin(tmp_path):
    source = tmp_path / "source.png"
    target = tmp_path / "paper.png"
    image = Image.new("RGB", (600, 800), (90, 40, 30))
    draw = ImageDraw.Draw(image)
    draw.rectangle((190, 40, 410, 760), fill=(210, 210, 200))
    draw.text((210, 100), "TOTAL 12.34", fill="black", font_size=20)
    image.save(source)
    metadata = PaperCorrector().correct(source, target)
    x0, y0, x1, y1 = metadata["source_box"]
    assert 0 < x0 < 190 < 410 < x1 < 600
    assert 0 < y0 < 40 < 760 < y1 < 800
    with Image.open(target) as cropped:
        np.testing.assert_array_equal(
            np.array(cropped)[100-y0:140-y0, 210-x0:390-x0],
            np.array(image)[100:140, 210:390],
        )
        assert cropped.getpixel((0, 0)) == (255, 255, 255)


@pytest.mark.parametrize("multiple", [False, True])
def test_ambiguous_or_missing_paper_fails_without_writing_output(tmp_path, multiple):
    source, target = tmp_path / "source.png", tmp_path / "paper.png"
    image = Image.new("RGB", (600, 800), (90, 40, 30))
    if multiple:
        draw = ImageDraw.Draw(image)
        draw.rectangle((40, 40, 230, 760), fill="white")
        draw.rectangle((370, 40, 560, 760), fill="white")
    image.save(source)
    with pytest.raises(ValueError, match="unambiguous"):
        PaperCorrector().correct(source, target)
    assert not target.exists()


def test_lab_compares_paper_and_original_without_coordinate_confusion(tmp_path):
    source = tmp_path / "source.png"
    image = Image.new("RGB", (600, 800), (90, 40, 30))
    ImageDraw.Draw(image).rectangle((190, 40, 410, 760), fill="white")
    image.save(source)

    class Engine:
        model_id = "test"
        packages = ()

        def __init__(self, **kwargs):
            pass

        def predict(self, path):
            return Prediction("TOTAL 12.34")

    with patch.dict("app.receipt_lab.ENGINES", {"test": Engine}):
        report = run_comparison(source, engines=["test"], output_dir=tmp_path / "run", correction="paper")
    assert report["status"] == "ok"
    assert report["correction"]["source_size"] == [600, 800]
    assert [r["coordinate_space"] for r in report["results"]] == ["original image pixels", "paper image pixels"]
