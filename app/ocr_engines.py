"""Optional, local OCR adapters. Heavy packages load only for selected engines.

Geometry is in pixels of the supplied image variant, never original-photo
coordinates after a warp. Scores retain engine semantics and are not calibrated.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from difflib import SequenceMatcher
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image


@dataclass
class Segment:
    text: str
    confidence: float | None = None
    polygon: list[list[float]] | None = None


@dataclass
class Prediction:
    text: str
    segments: list[Segment] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)


def package_versions(*names: str) -> dict[str, str]:
    result = {}
    for name in names:
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = "not installed"
    return result


def _rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.array(image.convert("RGB"))


class TesseractEngine:
    model_id = "tesseract/eng/psm6"
    packages = ("pytesseract",)

    def __init__(self, device: str = "cpu"):
        import pytesseract

        self.ocr = pytesseract
        self.model_id += f"/{pytesseract.get_tesseract_version()}"

    def predict(self, path: Path) -> Prediction:
        with Image.open(path) as image:
            data = self.ocr.image_to_data(
                image, lang="eng", config="--psm 6 --oem 1",
                output_type=self.ocr.Output.DICT, timeout=120,
            )
        lines: dict[tuple, list[str]] = {}
        segments = []
        for i, value in enumerate(data["text"]):
            text = value.strip()
            if not text:
                continue
            key = tuple(data[k][i] for k in ("page_num", "block_num", "par_num", "line_num"))
            lines.setdefault(key, []).append(text)
            x, y, w, h = (int(data[k][i]) for k in ("left", "top", "width", "height"))
            score = float(data["conf"][i])
            segments.append(Segment(text, score / 100 if score >= 0 else None,
                                    [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]))
        return Prediction("\n".join(" ".join(words) for words in lines.values()), segments)


class PaddleEngine:
    model_id = "PP-OCRv5_mobile_det+en_PP-OCRv5_mobile_rec+PP-LCNet_x1_0_textline_ori"
    packages = ("paddleocr", "paddlex", "paddlepaddle", "paddlepaddle-gpu")

    def __init__(self, device: str = "cpu"):
        from paddleocr import PaddleOCR

        self.ocr = PaddleOCR(
            device=device,
            text_detection_model_name="PP-OCRv5_mobile_det",
            text_recognition_model_name="en_PP-OCRv5_mobile_rec",
            text_det_limit_side_len=1600, text_det_limit_type="max",
            use_doc_orientation_classify=False, use_doc_unwarping=False,
            use_textline_orientation=True,
            # Paddle 3.3.1 oneDNN can fail on PP-OCRv5 with a PIR attribute error.
            # Use the portable CPU path; GPU inference does not use oneDNN.
            enable_mkldnn=False,
        )

    def predict(self, path: Path) -> Prediction:
        segments = []
        for result in self.ocr.predict(str(path)):
            for text, score, polygon in zip(
                result["rec_texts"], result["rec_scores"], result["rec_polys"], strict=True
            ):
                segments.append(Segment(str(text), float(score), np.asarray(polygon).tolist()))
        return Prediction("\n".join(s.text for s in segments), segments)


class UVDocCorrector:
    model_id = "PP-LCNet_x1_0_doc_ori+UVDoc"

    def __init__(self, device: str = "cpu"):
        from paddleocr import DocPreprocessor

        self.pipeline = DocPreprocessor(
            device=device, use_doc_orientation_classify=True, use_doc_unwarping=True,
            doc_orientation_classify_model_name="PP-LCNet_x1_0_doc_ori",
            doc_unwarping_model_name="UVDoc",
        )

    def correct(self, source: Path, target: Path) -> dict:
        result = next(iter(self.pipeline.predict(str(source))))
        # Paddle's output_img is BGR; its visualization is a three-image montage.
        # Feed only the corrected image to recognition, never the montage.
        bgr = np.asarray(result["output_img"])
        if bgr.ndim != 3 or bgr.shape[2] != 3 or min(bgr.shape[:2]) < 2:
            raise ValueError("UVDoc did not return a valid corrected color image")
        Image.fromarray(bgr[:, :, ::-1].astype(np.uint8)).save(target)
        return {"model": self.model_id, "angle": int(result["angle"]),
                "packages": package_versions(*PaddleEngine.packages)}


class GLMEngine:
    model_id = "zai-org/GLM-OCR"
    packages = ("transformers", "torch", "torchvision", "accelerate")
    family = "glm"

    def __init__(self, device: str = "cpu", max_new_tokens: int = 4096,
                 revision: str = "main"):
        import torch
        from transformers import AutoProcessor, GlmOcrForConditionalGeneration

        self.torch = torch
        self.max_new_tokens = max_new_tokens
        torch_device = "cuda:0" if device == "gpu:0" else device
        self.processor = AutoProcessor.from_pretrained(self.model_id, revision=revision)
        self.model = GlmOcrForConditionalGeneration.from_pretrained(
            # BF16 checkpoints can be extremely slow on CPUs without native BF16.
            self.model_id, revision=revision, dtype=torch.float32 if device == "cpu" else "auto",
        ).to(torch_device).eval()
        commit = getattr(self.model.config, "_commit_hash", None)
        if not commit:
            # Transformers versions may omit _commit_hash from the model config.
            from huggingface_hub import hf_hub_download

            config_path = hf_hub_download(self.model_id, "config.json", revision=revision, local_files_only=True)
            candidate = Path(config_path).parent.name
            if len(candidate) == 40 and all(c in "0123456789abcdef" for c in candidate):
                commit = candidate
        self.model_id += "@" + (commit or revision)

    def predict(self, path: Path) -> Prediction:
        messages = [{"role": "user", "content": [
            {"type": "image", "url": str(path.resolve())},
            {"type": "text", "text": "Text Recognition:"},
        ]}]
        inputs = self.processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True,
            return_dict=True, return_tensors="pt",
        ).to(self.model.device)
        with self.torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        generated = output[0][inputs["input_ids"].shape[1]:]
        text = self.processor.decode(generated, skip_special_tokens=True).strip()
        warnings = []
        if len(generated) >= self.max_new_tokens:
            warnings.append("Generation reached the token limit; text may be truncated.")
        # Generative OCR has no comparable recognition confidence or word boxes.
        return Prediction(text, warnings=warnings)


def _alignment_text(text: str) -> tuple[str, list[int]]:
    """Case/whitespace-insensitive matching with offsets into unmodified text."""
    characters, offsets = [], []
    for offset, char in enumerate(text):
        if char.isspace():
            if characters and characters[-1] != " ":
                characters.append(" ")
                offsets.append(offset)
        else:
            folded = char.casefold()
            characters.extend(folded)
            offsets.extend([offset] * len(folded))
    return "".join(characters), offsets


def merge_overlapping_text(previous: str, following: str) -> tuple[str, dict]:
    """Join overlapping crops using a substantial shared text anchor.

    Never replace characters from a dictionary/reference or force an uncertain
    match. Preserve both outputs on failure. Trimmed overlap is returned as
    evidence, allowing reviewers to inspect any differences at the seam.
    """
    left, left_offsets = _alignment_text(previous)
    right, right_offsets = _alignment_text(following)
    tail_start = max(0, len(left) - 600)
    matches = SequenceMatcher(None, left[tail_start:], right[:600], autojunk=False).get_matching_blocks()
    candidates = [m for m in matches if m.size >= 40
                  and len(right[m.b:m.b + m.size].split()) >= 5
                  and len(left) - (tail_start + m.a + m.size) <= 320
                  and m.b <= 320]
    if not candidates:
        return previous.rstrip() + "\n" + following.lstrip(), {"matched": False}
    match = max(candidates, key=lambda m: m.size)
    left_end = left_offsets[tail_start + match.a + match.size - 1] + 1
    right_end = right_offsets[match.b + match.size - 1] + 1
    return previous[:left_end] + following[right_end:], {
        "matched": True, "anchor_characters": match.size,
        "previous_overlap_tail": previous[left_end:],
        "following_overlap_prefix": following[:right_end],
    }


class GLMReceiptEngine(GLMEngine):
    """Read a long receipt, then reread its bottom to recover omitted footer text.

    This is one engine family with two observations, not independent consensus.
    Every pass and the overlap decision remain available in prediction metadata.
    """

    def predict(self, path: Path) -> Prediction:
        whole = super().predict(path)
        metadata = {"strategy": "whole-plus-tail-v1", "whole": whole.text,
                    "whole_warnings": whole.warnings}
        with Image.open(path) as source:
            # Short/wide documents already fit a single pass. Do not crop them.
            if source.height <= 800 or source.height <= 2 * source.width:
                whole.metadata.update(metadata, tail_skipped=True)
                return whole
            box = (0, source.height - 800, source.width, source.height)
            with tempfile.TemporaryDirectory(prefix="receipt-tail-") as directory:
                tail_path = Path(directory) / "tail.png"
                with source.crop(box) as crop:
                    crop.save(tail_path)
                try:
                    tail = super().predict(tail_path)
                except Exception as exc:
                    metadata.update(tail_box=list(box), tail_error=f"{type(exc).__name__}: {exc}")
                    return Prediction(whole.text, warnings=list(whole.warnings) + [
                        "Tail recognition failed; retained the whole-image output. " + metadata["tail_error"]
                    ], metadata=metadata)
        metadata.update(tail_box=list(box), tail=tail.text, tail_warnings=tail.warnings)
        warnings = list(whole.warnings) + [f"Tail: {w}" for w in tail.warnings]
        if not whole.text.strip() or not tail.text.strip():
            warnings.append("A recognition pass returned no text; review coverage.")
            metadata["seam"] = {"matched": False}
            return Prediction(whole.text if whole.text.strip() else tail.text,
                              warnings=warnings, metadata=metadata)
        text, seam = merge_overlapping_text(whole.text, tail.text)
        metadata["seam"] = seam
        if not seam["matched"]:
            warnings.append("Tail overlap could not be reconciled; both texts retained.")
        return Prediction(text, warnings=warnings, metadata=metadata)


class OpenOCREngine:
    model_id = "OpenOCR/mobile/onnx"
    packages = ("openocr-python", "onnxruntime")

    def __init__(self, device: str = "cpu"):
        from openocr import OpenOCR

        if device != "cpu":
            raise ValueError("The OpenOCR profile uses CPU ONNX; run it with --device cpu")
        self.ocr = OpenOCR(task="ocr", mode="mobile", backend="onnx", use_gpu="false")

    def predict(self, path: Path) -> Prediction:
        # Array API avoids OpenOCR writing a second, uncontrolled results directory.
        results, _ = self.ocr(img_numpy=_rgb(path)[:, :, ::-1].copy())
        segments = [Segment(str(item["transcription"]), float(item["score"]),
                            np.asarray(item["points"]).tolist()) for item in results[0]]
        return Prediction("\n".join(s.text for s in segments), segments)


class PARSeqEngine:
    model_id = "docTR/db_resnet50+parseq"
    packages = ("python-doctr", "torch", "torchvision")

    def __init__(self, device: str = "cpu"):
        from doctr.models import ocr_predictor

        self.ocr = ocr_predictor(
            det_arch="db_resnet50", reco_arch="parseq", pretrained=True,
            assume_straight_pages=False, export_as_straight_boxes=True,
        ).to("cuda:0" if device == "gpu:0" else device).eval()

    def predict(self, path: Path) -> Prediction:
        rgb = _rgb(path)
        height, width = rgb.shape[:2]
        page = self.ocr([rgb]).export()["pages"][0]
        segments, lines = [], []
        for block in page["blocks"]:
            for line in block["lines"]:
                lines.append(" ".join(word["value"] for word in line["words"]))
                for word in line["words"]:
                    (x0, y0), (x1, y1) = word["geometry"]
                    polygon = [[x0 * width, y0 * height], [x1 * width, y0 * height],
                               [x1 * width, y1 * height], [x0 * width, y1 * height]]
                    segments.append(Segment(word["value"], float(word["confidence"]), polygon))
        return Prediction("\n".join(lines), segments)


ENGINES = {"tesseract": TesseractEngine, "paddle": PaddleEngine, "glm": GLMEngine,
           "glm-receipt": GLMReceiptEngine,
           "openocr": OpenOCREngine, "parseq": PARSeqEngine}
