"""Local image and PDF ingestion with original-coordinate tracking."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps


@dataclass(frozen=True)
class Page:
    image: np.ndarray
    page_index: int
    original_width: int
    original_height: int
    original_to_image: np.ndarray


def _orientation_matrix(orientation: int, width: int, height: int) -> np.ndarray:
    # Matrices act on pixel-edge coordinates, so the far edge is width/height.
    matrices = {
        1: ((1, 0, 0), (0, 1, 0)),
        2: ((-1, 0, width), (0, 1, 0)),
        3: ((-1, 0, width), (0, -1, height)),
        4: ((1, 0, 0), (0, -1, height)),
        5: ((0, 1, 0), (1, 0, 0)),
        6: ((0, -1, height), (1, 0, 0)),
        7: ((0, -1, height), (-1, 0, width)),
        8: ((0, 1, 0), (-1, 0, width)),
    }
    if orientation not in matrices:
        raise ValueError(f"Unsupported EXIF orientation: {orientation}")
    return np.array((*matrices[orientation], (0, 0, 1)), dtype=np.float64)


def _check_size(width: int, height: int, max_pixels: int) -> None:
    if width <= 0 or height <= 0 or width * height > max_pixels:
        raise ValueError(f"Image dimensions {width}x{height} exceed the allowed pixel limit")


def load_pages(path: str | Path, *, pdf_dpi: int = 200, max_pages: int = 50,
               max_pixels: int = 40_000_000, max_total_pixels: int = 80_000_000,
               max_bytes: int = 100_000_000) -> list[Page]:
    """Load pages without writing images; PDF coordinates refer to rendered pixels."""
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Input file not found: {source}")
    if min(pdf_dpi, max_pages, max_pixels, max_total_pixels, max_bytes) <= 0:
        raise ValueError("Input limits and PDF DPI must be positive")
    if source.stat().st_size > max_bytes:
        raise ValueError("Input file exceeds the byte limit")

    if source.suffix.lower() == ".pdf":
        try:
            import pymupdf
        except ImportError as exc:
            raise RuntimeError("PDF input requires PyMuPDF") from exc
        pages: list[Page] = []
        total_pixels = 0
        with pymupdf.open(str(source)) as document:
            if document.page_count > max_pages:
                raise ValueError(f"PDF exceeds page limit ({max_pages})")
            for index, page in enumerate(document):
                scale = pdf_dpi / 72
                width = int(np.ceil(page.rect.width * scale))
                height = int(np.ceil(page.rect.height * scale))
                _check_size(width, height, max_pixels)
                total_pixels += width * height
                if total_pixels > max_total_pixels:
                    raise ValueError("PDF exceeds the total pixel limit")
                pixmap = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
                rgb = np.frombuffer(pixmap.samples, dtype=np.uint8).reshape(
                    pixmap.height, pixmap.width, pixmap.n
                )
                image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                pages.append(Page(image, index, pixmap.width, pixmap.height, np.eye(3)))
        return pages

    if source.suffix.lower() in (".heic", ".heif"):
        try:
            from pillow_heif import register_heif_opener
        except ImportError as exc:
            raise RuntimeError("HEIC input requires pillow-heif") from exc
        register_heif_opener()

    pages = []
    total_pixels = 0
    with Image.open(source) as image:
        page_count = getattr(image, "n_frames", 1)
        if page_count > max_pages:
            raise ValueError(f"Image exceeds page limit ({max_pages})")
        for index in range(page_count):
            image.seek(index)
            width, height = image.size
            _check_size(width, height, max_pixels)
            total_pixels += width * height
            if total_pixels > max_total_pixels:
                raise ValueError("Image exceeds the total pixel limit")
            orientation = image.getexif().get(274, 1)
            transform = _orientation_matrix(orientation, width, height)
            oriented = ImageOps.exif_transpose(image).convert("RGB")
            bgr = cv2.cvtColor(np.asarray(oriented), cv2.COLOR_RGB2BGR)
            pages.append(Page(bgr, index, width, height, transform))
    return pages
