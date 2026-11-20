from PIL import Image, UnidentifiedImageError
from typing import Tuple, Optional
import os
import mimetypes


def is_valid_image(file_path: str, raise_on_error: bool = False) -> bool:
    """
    Checks whether a file is a valid, loadable image.

    Args:
        file_path (str): Path to the image.
        raise_on_error (bool): If True, raise exception instead of returning False.

    Returns:
        bool: True if valid image, else False or raises error.
    """
    try:
        with Image.open(file_path) as img:
            img.verify()
        return True
    except (UnidentifiedImageError, FileNotFoundError, OSError) as e:
        if raise_on_error:
            raise e
        return False


def validate_image_format(file_path: str, allowed_formats: Optional[Tuple[str]] = None) -> bool:
    """
    Checks file extension and mimetype against allowed formats.

    Args:
        file_path (str): Path to image file.
        allowed_formats (Tuple[str]): E.g., ('jpeg', 'png', 'webp')

    Returns:
        bool: True if file format is acceptable.
    """
    if not os.path.exists(file_path):
        return False

    mime_type, _ = mimetypes.guess_type(file_path)
    if not mime_type or not mime_type.startswith("image/"):
        return False

    ext = mime_type.split("/")[-1].lower()
    return ext in allowed_formats if allowed_formats else True


def get_image_metadata(file_path: str) -> Optional[dict]:
    """
    Returns basic metadata: format, size, mode.

    Args:
        file_path (str): Path to image file.

    Returns:
        dict or None
    """
    try:
        with Image.open(file_path) as img:
            return {
                "format": img.format,
                "size": img.size,
                "mode": img.mode,
                "width": img.width,
                "height": img.height,
            }
    except Exception:
        return None


def load_image(file_path: str) -> Optional[Image.Image]:
    """
    Safely loads and returns a PIL image object.

    Returns:
        PIL.Image or None
    """
    try:
        return Image.open(file_path)
    except Exception:
        return None
