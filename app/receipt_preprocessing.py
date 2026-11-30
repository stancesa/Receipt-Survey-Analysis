"""Preprocessing variants with reversible projective geometry."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
import pytesseract

from app.preprocess import (
    adaptive_binarize, apply_clahe, crop_to_receipt_border, lift_shadows,
    normalize_illumination, order_quad,
)
from app.receipt_input import Page
from app.receipt_intake import ImageQuality, assess_image_quality


@dataclass(frozen=True)
class Variant:
    name: str
    image: np.ndarray
    original_to_variant: np.ndarray
    page_index: int
    region_index: int = 0

    def to_original(self, points: np.ndarray) -> np.ndarray:
        points = np.asarray(points, dtype=np.float64).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(points, np.linalg.inv(self.original_to_variant)).reshape(-1, 2)


def _orient(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, str | None]:
    try:
        result = pytesseract.image_to_osd(image, output_type=pytesseract.Output.DICT)
    except (pytesseract.TesseractNotFoundError, pytesseract.TesseractError):
        return image, np.eye(3), "orientation_detection_unavailable"
    rotation = int(result["rotate"])
    if float(result["orientation_conf"]) < 5:
        return image, np.eye(3), "orientation_detection_uncertain"
    height, width = image.shape[:2]
    if rotation == 0:
        return image, np.eye(3), None
    if rotation == 90:
        return (cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE),
                np.array([[0, -1, height], [1, 0, 0], [0, 0, 1]], dtype=np.float64), None)
    if rotation == 180:
        return (cv2.rotate(image, cv2.ROTATE_180),
                np.array([[-1, 0, width], [0, -1, height], [0, 0, 1]], dtype=np.float64), None)
    if rotation == 270:
        return (cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE),
                np.array([[0, 1, 0], [-1, 0, width], [0, 0, 1]], dtype=np.float64), None)
    return image, np.eye(3), "orientation_detection_invalid"


def _deskew(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, str | None]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    edges = cv2.Canny(gray, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 1800, threshold=60,
                            minLineLength=max(50, width // 8), maxLineGap=20)
    angles: list[tuple[float, float]] = []
    if lines is not None:
        for x1, y1, x2, y2 in lines.reshape(-1, 4):
            dx, dy = float(x2 - x1), float(y2 - y1)
            if dx < 0:
                dx, dy = -dx, -dy
            angle = float(np.degrees(np.arctan2(dy, dx)))
            if abs(angle) <= 15:
                angles.append((angle, float(np.hypot(dx, dy))))
    if not angles:
        return image, np.eye(3), "deskew_uncertain"
    angles.sort()
    half_length = sum(length for _, length in angles) / 2
    cumulative = 0.0
    angle = 0.0
    for angle, length in angles:
        cumulative += length
        if cumulative >= half_length:
            break
    if abs(angle) < 0.2:
        return image, np.eye(3), None
    affine = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1)
    cosine, sine = abs(affine[0, 0]), abs(affine[0, 1])
    new_width = int(np.ceil(height * sine + width * cosine))
    new_height = int(np.ceil(height * cosine + width * sine))
    if new_width * new_height > 40_000_000:
        raise ValueError("Deskewed image exceeds pixel limit")
    affine[0, 2] += (new_width - width) / 2
    affine[1, 2] += (new_height - height) / 2
    rotated = cv2.warpAffine(image, affine, (new_width, new_height),
                             flags=cv2.INTER_LINEAR, borderValue=(255, 255, 255))
    return rotated, np.vstack((affine, [0, 0, 1])), None


def build_variants(page: Page, *, rectify: bool = False, target_width: int = 900,
                   enhance: bool = True, orient: bool = False,
                   deskew: bool = False, region_index: int = 0) -> tuple[ImageQuality, list[Variant], list[str]]:
    """Produce variants without silently cropping by default."""
    if target_width <= 0:
        raise ValueError("target_width must be positive")
    image = page.image
    quality = assess_image_quality(image)
    transform = page.original_to_image.copy()
    warnings = ["dewarp_unavailable"]
    if orient:
        image, orientation_transform, warning = _orient(image)
        transform = orientation_transform @ transform
        if warning:
            warnings.append(warning)
    else:
        warnings.append("orientation_detection_disabled")
    if rectify:
        cropped, quad = crop_to_receipt_border(image)
        if quad is None:
            warnings.append("receipt_boundary_not_found")
        else:
            height, width = cropped.shape[:2]
            destination = np.array([[0, 0], [width - 1, 0],
                                    [0, height - 1], [width - 1, height - 1]], dtype=np.float32)
            warp = cv2.getPerspectiveTransform(order_quad(quad), destination)
            if not np.isfinite(warp).all() or abs(np.linalg.det(warp)) < 1e-12:
                warnings.append("receipt_boundary_transform_invalid")
            else:
                image = cv2.warpPerspective(image, warp, (width, height),
                                            flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255))
                transform = warp @ transform
                warnings.append("single_receipt_crop_may_exclude_content")

    if deskew:
        image, skew_transform, warning = _deskew(image)
        transform = skew_transform @ transform
        if warning:
            warnings.append(warning)
    else:
        warnings.append("deskew_disabled")

    h, w = image.shape[:2]
    new_width = target_width
    new_height = max(1, round(h * target_width / w))
    # Avoid unbounded enlargement of narrow, tall images.
    if new_width * new_height > 40_000_000:
        raise ValueError("Normalized image exceeds pixel limit")
    interpolation = cv2.INTER_AREA if new_width < w else cv2.INTER_CUBIC
    image = cv2.resize(image, (new_width, new_height), interpolation=interpolation)
    scale = np.diag([new_width / w, new_height / h, 1.0])
    transform = scale @ transform
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    variants = [Variant("gray", gray, transform, page.page_index, region_index)]
    if enhance:
        shadow = lift_shadows(gray)
        normalized = normalize_illumination(shadow)
        clahe = apply_clahe(normalized, clip=1.25, grid=(16, 16))
        variants.extend([
            Variant("clahe", clahe, transform, page.page_index, region_index),
            Variant("binary", adaptive_binarize(clahe, block=51, C=5), transform, page.page_index, region_index),
        ])
    return quality, variants, warnings
