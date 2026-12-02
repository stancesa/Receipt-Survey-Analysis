"""Conservative paper isolation; no text reconstruction or receipt-specific boxes."""

from pathlib import Path

import numpy as np
from PIL import Image


class PaperCorrector:
    """Isolate a bright, low-saturation, elongated sheet from a colored background.

    Morphology affects only the segmentation mask. Pixels inside the paper are
    copied verbatim, with a margin around the detected contour. If segmentation
    is ambiguous, fail explicitly so the comparison keeps the original image.
    """

    def correct(self, source: Path, target: Path) -> dict:
        import cv2

        with Image.open(source) as image:
            rgb = np.array(image.convert("RGB"))
        height, width = rgb.shape[:2]
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        mask = ((hsv[:, :, 1] < 35) & (hsv[:, :, 2] > 125)).astype(np.uint8) * 255
        # Scale kernels to the image, keeping them odd and within small images.
        unit = max(1, round(min(height, width) / 150))
        close_size = unit | 1
        open_size = (round(unit * 1.5)) | 1
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((close_size, close_size), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((open_size, open_size), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        candidates = []
        for contour in contours:
            area = cv2.contourArea(contour)
            x, y, w, h = cv2.boundingRect(contour)
            fraction = area / (height * width)
            if not 0.08 <= fraction <= 0.95 or max(w, h) / min(w, h) < 1.5:
                continue
            if area / (w * h) < 0.75:
                continue
            candidates.append((area, contour, (x, y, w, h)))
        candidates.sort(key=lambda item: item[0], reverse=True)
        if not candidates or (len(candidates) > 1 and candidates[1][0] > candidates[0][0] * 0.5):
            raise ValueError("No unambiguous paper region; retain the original image")
        _, contour, (x, y, w, h) = candidates[0]
        margin = max(4, unit)
        x0, y0 = max(0, x - margin), max(0, y - margin)
        x1, y1 = min(width, x + w + margin), min(height, y + h + margin)
        paper_mask = np.zeros_like(mask)
        cv2.drawContours(paper_mask, [contour], -1, 255, cv2.FILLED)
        dilate_size = max(3, unit // 2) | 1
        paper_mask = cv2.dilate(paper_mask, np.ones((dilate_size, dilate_size), np.uint8))
        isolated = rgb.copy()
        isolated[paper_mask == 0] = 255
        Image.fromarray(isolated[y0:y1, x0:x1]).save(target)
        return {
            "method": "low-saturation-paper-mask-v1",
            "source_box": [x0, y0, x1, y1],
            "source_size": [width, height],
            "parameters": {"max_saturation": 35, "min_value": 125,
                           "close_size": close_size, "open_size": open_size},
        }
