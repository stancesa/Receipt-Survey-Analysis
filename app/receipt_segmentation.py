"""Conservative, opt-in detection of separated bright receipt regions."""
from __future__ import annotations

import cv2
import numpy as np

from app.receipt_input import Page


def segment_receipts(page: Page) -> list[Page]:
    """Split only when at least two separated, paper-like regions are found."""
    image = page.image
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    blurred = cv2.GaussianBlur(gray, (7, 7), 0)
    _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11)), iterations=2)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes: list[tuple[int, int, int, int]] = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = w * h
        if area < height * width * .04 or area > height * width * .85:
            continue
        if max(h / w, w / h) < 1.3 or cv2.contourArea(contour) / area < .7:
            continue
        boxes.append((x, y, w, h))
    if len(boxes) < 2:
        return [page]
    segments = []
    for x, y, w, h in sorted(boxes, key=lambda box: (box[1], box[0])):
        crop_transform = np.array([[1., 0., -x], [0., 1., -y], [0., 0., 1.]])
        segments.append(Page(image[y:y + h, x:x + w].copy(), page.page_index,
                             page.original_width, page.original_height,
                             crop_transform @ page.original_to_image))
    return segments
