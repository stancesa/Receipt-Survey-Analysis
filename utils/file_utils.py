from pathlib import Path
from datetime import datetime
from typing import Optional, Union, Callable
import uuid
import mimetypes
import os
from functools import wraps

# -------------------- File Router --------------------

ROUTE_MAP = {
    "receipt": "data/receipts",
    "llm": "data/logs",
    "default": "data/files"
}

def auto_route_file(file_type: str = "default"):
    """
    Decorator to auto-set the output_dir in save_file based on file_type.
    """
    def decorator(func: Callable):
        @wraps(func)
        def wrapper(*args, **kwargs):
            kwargs["output_dir"] = ROUTE_MAP.get(file_type, ROUTE_MAP["default"])
            return func(*args, **kwargs)
        return wrapper
    return decorator

def route_save_file(
    file_stream,
    file_type: str = "default",
    extension: Optional[str] = None,
    **kwargs
) -> str:
    """
    Helper to route save_file calls by file_type without using decorators.
    """
    output_dir = ROUTE_MAP.get(file_type, ROUTE_MAP["default"])
    return save_file(file_stream, output_dir=output_dir, extension=extension, **kwargs)

# -------------------- File Saver --------------------

def save_file(
    file_stream,
    output_dir: str = "data/files",
    filename: Optional[str] = None,
    extension: Optional[str] = None,
    validate_extension: bool = False,
    allowed_extensions: Optional[set] = None,
    return_full_path: bool = False
) -> str:
    """
    Saves a file-like object to disk with options for routing, naming, and validation.

    Args:
        file_stream: File-like object (with `.read()`).
        output_dir (str): Destination folder.
        filename (Optional[str]): Filename to use (auto-generated if None).
        extension (Optional[str]): Used only if filename is not provided.
        validate_extension (bool): Enforce extension validation.
        allowed_extensions (Optional[set]): Valid extensions if validation is enabled.
        return_full_path (bool): Return full path or relative path.

    Returns:
        str: Path to saved file.
    """
    if allowed_extensions is None:
        allowed_extensions = {".jpg", ".jpeg", ".png", ".txt", ".pdf", ".webp", ".json"}

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # Generate filename
    if filename is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        unique_id = uuid.uuid4().hex[:6]
        ext = extension if extension else ".txt"
        filename = f"file_{timestamp}_{unique_id}{ext}"
    else:
        ext = Path(filename).suffix.lower()

    # Validate file extension
    if validate_extension:
        if not ext:
            raise ValueError("No extension found in filename.")
        if ext not in allowed_extensions:
            raise ValueError(f"Extension '{ext}' is not allowed.")

    file_path = Path(output_dir) / filename

    try:
        # Rewind the stream (if applicable)
        if hasattr(file_stream, "seek"):
            file_stream.seek(0)

        content = file_stream.read()

        # Convert text content to bytes
        if isinstance(content, str):
            content = content.encode("utf-8")

        with open(file_path, "wb") as f:
            f.write(content)

    except Exception as e:
        raise IOError(f"Failed to save file: {e}")

    return str(file_path.resolve()) if return_full_path else str(file_path)