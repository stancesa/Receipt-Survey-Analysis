"""Local OCR adapters and spatial line-level selection.

Token text is unredacted and must remain in memory. Callers must redact before
serializing, logging, or persisting any OCR output.
"""
from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher
from importlib.metadata import PackageNotFoundError, version
from typing import Protocol

import numpy as np
import pytesseract

from app.receipt_preprocessing import Variant


class EngineUnavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class Token:
    id: str
    text: str
    confidence: float
    engine: str
    variant: str
    layout_quad: tuple[tuple[float, float], ...]
    original_quad: tuple[tuple[float, float], ...]


@dataclass(frozen=True)
class Line:
    tokens: tuple[Token, ...]

    @property
    def text(self) -> str:
        return " ".join(token.text for token in self.tokens)

    @property
    def confidence(self) -> float:
        return sum(token.confidence for token in self.tokens) / len(self.tokens)

    @property
    def y_bounds(self) -> tuple[float, float]:
        ys = [point[1] for token in self.tokens for point in token.layout_quad]
        return min(ys), max(ys)


@dataclass(frozen=True)
class MergedLine:
    selected: Line
    alternatives: tuple[Line, ...]


class OcrEngine(Protocol):
    name: str

    def recognize(self, variant: Variant) -> list[Token]: ...

    def version(self) -> str: ...


def _token(variant: Variant, engine: str, index: int, text: str, confidence: float,
           points: np.ndarray) -> Token:
    original = variant.to_original(points)
    return Token(
        id=f"{variant.page_index}:{variant.region_index}:{engine}:{variant.name}:{index}",
        text=text,
        confidence=confidence,
        engine=engine,
        variant=variant.name,
        layout_quad=tuple((float(x), float(y)) for x, y in points),
        original_quad=tuple((float(x), float(y)) for x, y in original),
    )


class TesseractEngine:
    name = "tesseract"

    def __init__(self, *, language: str = "eng", psm: int = 6) -> None:
        self.language = language
        self.psm = psm

    def version(self) -> str:
        try:
            return str(pytesseract.get_tesseract_version()).splitlines()[0]
        except pytesseract.TesseractNotFoundError as exc:
            raise EngineUnavailable("Tesseract binary not found on PATH") from exc

    def recognize(self, variant: Variant) -> list[Token]:
        image = variant.image
        height, width = image.shape[:2]
        tile_height = max(320, 1_500_000 // max(width, 1))
        overlap = min(180, tile_height // 8)
        tokens: list[Token] = []
        top = 0
        while top < height:
            bottom = min(height, top + tile_height)
            overlap_tokens = [token for token in tokens
                              if max(point[1] for point in token.layout_quad) >= top]
            try:
                data = pytesseract.image_to_data(
                    image[top:bottom], lang=self.language,
                    config=f"--oem 1 --psm {self.psm} -c preserve_interword_spaces=1",
                    output_type=pytesseract.Output.DICT,
                )
            except pytesseract.TesseractNotFoundError as exc:
                raise EngineUnavailable("Tesseract binary not found on PATH") from exc
            except pytesseract.TesseractError as exc:
                raise EngineUnavailable("Tesseract failed; check the binary and installed language data") from exc
            for index, value in enumerate(data["text"]):
                text = value.strip()
                confidence = float(data["conf"][index])
                if not text or confidence < 0:
                    continue
                x, y = int(data["left"][index]), int(data["top"][index]) + top
                w, h = int(data["width"][index]), int(data["height"][index])
                points = np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h]],
                                  dtype=np.float64)
                candidate = _token(variant, self.name, len(tokens), text, confidence / 100, points)
                # Overlapping tiles can return the same word twice.
                if any(_same_token(candidate, previous) for previous in overlap_tokens):
                    continue
                tokens.append(candidate)
            if bottom == height:
                break
            top = bottom - overlap
        return tokens


class EasyOcrEngine:
    name = "easyocr"

    def __init__(self, *, languages: tuple[str, ...] = ("en",), gpu: bool = False) -> None:
        self.languages = languages
        self.gpu = gpu
        self._reader = None

    def version(self) -> str:
        try:
            return version("easyocr")
        except PackageNotFoundError as exc:
            raise EngineUnavailable("EasyOCR is not installed") from exc

    def recognize(self, variant: Variant) -> list[Token]:
        try:
            import easyocr
        except ImportError as exc:
            raise EngineUnavailable("EasyOCR is not installed or a dependency is missing") from exc
        except (OSError, RuntimeError) as exc:
            raise EngineUnavailable("EasyOCR dependencies failed to load") from exc
        if self._reader is None:
            try:
                self._reader = easyocr.Reader(list(self.languages), gpu=self.gpu, download_enabled=False)
            except (FileNotFoundError, RuntimeError, OSError) as exc:
                raise EngineUnavailable(
                    "EasyOCR initialization failed; install local weights and check the GPU configuration"
                ) from exc
        try:
            result = self._reader.readtext(variant.image, detail=1, paragraph=False)
        except (RuntimeError, OSError) as exc:
            raise EngineUnavailable("EasyOCR inference failed; check the device and local models") from exc
        tokens = []
        for points, text, confidence in result:
            if text.strip():
                tokens.append(_token(variant, self.name, len(tokens), text.strip(), float(confidence),
                                     np.asarray(points, dtype=np.float64)))
        return tokens


def _same_token(left: Token, right: Token) -> bool:
    if left.text.casefold() != right.text.casefold():
        return False
    a = np.asarray(left.layout_quad)
    b = np.asarray(right.layout_quad)
    return bool(np.linalg.norm(a.mean(axis=0) - b.mean(axis=0)) < max(
        3, min(np.ptp(a[:, 1]), np.ptp(b[:, 1])) * 0.5
    ))


def _bounds(token: Token) -> tuple[float, float, float]:
    points = np.asarray(token.layout_quad)
    return float(points[:, 0].min()), float(points[:, 1].min()), float(points[:, 1].max())


def _aligned(a: tuple[float, float], b: tuple[float, float]) -> bool:
    center_distance = abs((a[0] + a[1] - b[0] - b[1]) / 2)
    return center_distance <= max(3.0, min(a[1] - a[0], b[1] - b[0]) * 0.6)


def reconstruct_lines(tokens: list[Token]) -> list[Line]:
    """Reconstruct lines for one engine and variant using image-space alignment."""
    groups: list[list[Token]] = []
    for token in sorted(tokens, key=lambda item: (_bounds(item)[1], _bounds(item)[0])):
        _, y1, y2 = _bounds(token)
        for group in groups:
            representative = Line(tuple(group)).y_bounds
            if _aligned((y1, y2), representative):
                group.append(token)
                break
        else:
            groups.append([token])
    return [Line(tuple(sorted(group, key=lambda item: _bounds(item)[0]))) for group in groups]


def merge_lines(lines: list[Line]) -> list[MergedLine]:
    """Select a complete line by agreement, retaining disagreements as alternatives."""
    groups: list[list[Line]] = []
    for line in sorted(lines, key=lambda item: item.y_bounds[0]):
        for group in groups:
            # At most one line per engine/variant participates in one vote.
            if (_aligned(line.y_bounds, group[0].y_bounds)
                    and not any((old.tokens[0].engine, old.tokens[0].variant)
                                == (line.tokens[0].engine, line.tokens[0].variant) for old in group)):
                group.append(line)
                break
        else:
            groups.append([line])
    merged = []
    for group in groups:
        def rank(candidate: Line) -> tuple[float, float]:
            normalized = candidate.text.casefold()
            agreement = sum(SequenceMatcher(None, normalized, other.text.casefold()).ratio()
                            for other in group)
            return agreement, candidate.confidence

        selected = max(group, key=rank)
        merged.append(MergedLine(selected, tuple(line for line in group if line is not selected)))
    return merged


def run_ensemble(variants: list[Variant], engines: list[OcrEngine]) -> tuple[list[MergedLine], list[str]]:
    if not engines or not variants:
        raise ValueError("At least one OCR engine and variant are required")
    lines: list[Line] = []
    warnings: list[str] = []
    successes = 0
    for engine in engines:
        for variant in variants:
            try:
                tokens = engine.recognize(variant)
            except EngineUnavailable as exc:
                warnings.append(f"{engine.name}/{variant.name}: {exc}")
                break
            successes += 1
            lines.extend(reconstruct_lines(tokens))
    if not successes:
        raise EngineUnavailable("No OCR engine succeeded: " + "; ".join(warnings))
    return merge_lines(lines), warnings
