"""Evaluation helpers. Scores do not expose receipt content."""
from __future__ import annotations

import re
from collections import Counter
from decimal import Decimal, InvalidOperation
from typing import Any, Sequence

import cv2
import numpy as np

from app.receipt_pipeline import redact_ocr_text


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", redact_ocr_text(text).casefold()).strip()


def edit_distance(reference: Sequence[str], prediction: Sequence[str]) -> int:
    previous = list(range(len(prediction) + 1))
    for i, original in enumerate(reference, 1):
        current = [i]
        for j, observed in enumerate(prediction, 1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (original != observed)))
        previous = current
    return previous[-1]


def text_errors(reference: str, prediction: str) -> tuple[int, int, int, int]:
    reference = normalize_text(reference)
    prediction = normalize_text(prediction)
    ref_words, pred_words = reference.split(), prediction.split()
    return (edit_distance(reference, prediction), len(reference),
            edit_distance(ref_words, pred_words), len(ref_words))


def normalize_field(name: str, value: Any) -> str | None:
    if value is None:
        return None
    if name in ("total", "tax", "subtotal", "amount", "unitPrice"):
        try:
            return str(Decimal(str(value)).normalize())
        except InvalidOperation:
            return normalize_text(str(value))
    return normalize_text(str(value))


def field_counts(name: str, reference: Any, prediction: Any) -> tuple[int, int, int, bool]:
    expected = normalize_field(name, reference)
    actual = normalize_field(name, prediction)
    match = expected == actual
    tp = int(match and expected is not None)
    fp = int(actual is not None and not match)
    fn = int(expected is not None and not match)
    return tp, fp, fn, match


def item_counts(reference: list[dict[str, Any]], prediction: list[dict[str, Any]]) -> tuple[int, int, int]:
    def key(item: dict[str, Any]) -> tuple[str | None, str | None]:
        return normalize_field("description", item.get("description")), normalize_field("amount", item.get("amount"))
    expected = Counter(map(key, reference))
    actual = Counter(map(key, prediction))
    tp = sum((expected & actual).values())
    return tp, sum(actual.values()) - tp, sum(expected.values()) - tp


def quad_iou(reference: list[dict[str, float]], prediction: list[dict[str, float]]) -> float:
    a = cv2.convexHull(np.array([[p["x"], p["y"]] for p in reference], dtype=np.float32))
    b = cv2.convexHull(np.array([[p["x"], p["y"]] for p in prediction], dtype=np.float32))
    area_a, area_b = cv2.contourArea(a), cv2.contourArea(b)
    intersection, _ = cv2.intersectConvexConvex(a, b)
    union = area_a + area_b - intersection
    return float(intersection / union) if union > 0 else 0.0
