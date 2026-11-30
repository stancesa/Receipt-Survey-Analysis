"""Local SQLite archive for explicitly approved original receipt images."""
from __future__ import annotations

import hashlib
import io
import json
import sqlite3
import uuid
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from PIL import Image, UnidentifiedImageError

from app.utils import PAN_RE


_APPLICATION_ID = 0x52435054
_SCHEMA_VERSION = 1
MAX_IMAGE_BYTES = 100_000_000
_MAX_IMAGE_PIXELS = 40_000_000


@dataclass(frozen=True)
class ArchivedImage:
    sha256: str
    media_type: str
    data: bytes


@contextmanager
def _connection(path: str | Path, *, create: bool = False) -> Iterator[sqlite3.Connection]:
    database = Path(path).resolve()
    if not create and not database.is_file():
        raise FileNotFoundError("Receipt archive does not exist")
    with closing(sqlite3.connect(str(database))) as conn:
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA secure_delete = ON")
        yield conn


def initialize_archive(path: str | Path) -> None:
    """Create the archive or verify its supported schema version."""
    with _connection(path, create=True) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        application_id = conn.execute("PRAGMA application_id").fetchone()[0]
        version = conn.execute("PRAGMA user_version").fetchone()[0]
        if application_id == _APPLICATION_ID and version == _SCHEMA_VERSION:
            return
        tables = conn.execute(
            "SELECT name FROM sqlite_master WHERE type IN ('table', 'view') AND name NOT LIKE 'sqlite_%'"
        ).fetchone()
        if application_id != 0 or version != 0 or tables:
            raise ValueError("Database is not an empty or supported receipt archive")
        conn.execute("CREATE TABLE receipts (id TEXT PRIMARY KEY, result_json TEXT NOT NULL)")
        conn.execute(
            "CREATE TABLE image_blobs (sha256 TEXT PRIMARY KEY, media_type TEXT NOT NULL, data BLOB NOT NULL)"
        )
        conn.execute(
            "CREATE TABLE receipt_images (receipt_id TEXT NOT NULL REFERENCES receipts(id) ON DELETE CASCADE, "
            "position INTEGER NOT NULL CHECK(position >= 0), "
            "sha256 TEXT NOT NULL REFERENCES image_blobs(sha256), PRIMARY KEY(receipt_id, position))"
        )
        conn.execute(f"PRAGMA application_id = {_APPLICATION_ID}")
        conn.execute(f"PRAGMA user_version = {_SCHEMA_VERSION}")


def _checked_connection(conn: sqlite3.Connection) -> None:
    application_id = conn.execute("PRAGMA application_id").fetchone()[0]
    version = conn.execute("PRAGMA user_version").fetchone()[0]
    if application_id != _APPLICATION_ID or version != _SCHEMA_VERSION:
        raise ValueError("Database is not a supported receipt archive")


def _json_text(result: dict[str, object]) -> str:
    if not isinstance(result, dict):
        raise ValueError("Receipt JSON must be an object")

    def values(value: object) -> Iterator[str]:
        if isinstance(value, dict):
            for key, child in value.items():
                if not isinstance(key, str):
                    raise ValueError("Receipt JSON keys must be strings")
                yield key
                yield from values(child)
        elif isinstance(value, (list, tuple)):
            numeric_parts: list[str] = []
            for child in value:
                if isinstance(child, str) and child.strip() and all(
                    char.isdigit() or char.isspace() or char == "-" for char in child
                ):
                    numeric_parts.append(child)
                else:
                    if numeric_parts:
                        yield " ".join(numeric_parts)
                        numeric_parts.clear()
                yield from values(child)
            if numeric_parts:
                yield " ".join(numeric_parts)
        elif isinstance(value, (str, int)) and not isinstance(value, bool):
            yield str(value)

    text = json.dumps(result, ensure_ascii=False, allow_nan=False)
    if any(PAN_RE.search(value) for value in values(result)):
        raise ValueError("Receipt JSON contains an unredacted PAN-like number")
    return text


def _image(data: bytes) -> ArchivedImage:
    if not data or len(data) > MAX_IMAGE_BYTES:
        raise ValueError("Original image is empty or exceeds the byte limit")
    try:
        with Image.open(io.BytesIO(data)) as image:
            if image.format not in ("JPEG", "PNG"):
                raise ValueError("Original images must be PNG or JPEG")
            if image.width * image.height > _MAX_IMAGE_PIXELS:
                raise ValueError("Original image exceeds the pixel limit")
            media_type = "image/jpeg" if image.format == "JPEG" else "image/png"
            image.verify()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Original image is invalid or exceeds the pixel limit") from exc
    return ArchivedImage(hashlib.sha256(data).hexdigest(), media_type, data)


def create_receipt(path: str | Path, result: dict[str, object], images: list[bytes], *,
                   confirmed_no_full_pan: bool) -> str:
    """Atomically store one result and its ordered original images."""
    if not confirmed_no_full_pan:
        raise ValueError("Confirm that original images contain no full card numbers")
    if not images:
        raise ValueError("At least one original image is required")
    if len(images) > 50 or sum(map(len, images)) > MAX_IMAGE_BYTES:
        raise ValueError("Original images exceed the count or total byte limit")
    result_json = _json_text(result)
    originals = [_image(data) for data in images]
    receipt_id = uuid.uuid4().hex
    with _connection(path) as conn, conn:
        _checked_connection(conn)
        conn.execute("INSERT INTO receipts(id, result_json) VALUES (?, ?)", (receipt_id, result_json))
        for position, image in enumerate(originals):
            cursor = conn.execute(
                "INSERT OR IGNORE INTO image_blobs(sha256, media_type, data) VALUES (?, ?, ?)",
                (image.sha256, image.media_type, image.data),
            )
            if cursor.rowcount == 0:
                existing = conn.execute(
                    "SELECT media_type, data FROM image_blobs WHERE sha256 = ?", (image.sha256,)
                ).fetchone()
                if existing != (image.media_type, image.data):
                    raise ValueError("Stored original image failed integrity verification")
            conn.execute("INSERT INTO receipt_images(receipt_id, position, sha256) VALUES (?, ?, ?)",
                         (receipt_id, position, image.sha256))
    return receipt_id


def get_receipt(path: str | Path, receipt_id: str) -> tuple[dict[str, object], list[ArchivedImage]]:
    """Return stored JSON and original images in their input order."""
    with _connection(path) as conn:
        _checked_connection(conn)
        conn.execute("BEGIN")
        row = conn.execute("SELECT result_json FROM receipts WHERE id = ?", (receipt_id,)).fetchone()
        if row is None:
            raise KeyError("Receipt not found")
        image_rows = conn.execute(
            "SELECT b.sha256, b.media_type, b.data FROM receipt_images AS i "
            "JOIN image_blobs AS b ON b.sha256 = i.sha256 WHERE i.receipt_id = ? ORDER BY i.position",
            (receipt_id,),
        ).fetchall()
    images = [ArchivedImage(*image_row) for image_row in image_rows]
    if any(hashlib.sha256(image.data).hexdigest() != image.sha256 for image in images):
        raise ValueError("Stored original image failed integrity verification")
    return json.loads(row[0]), images


def delete_receipt(path: str | Path, receipt_id: str) -> None:
    """Delete a receipt and remove image blobs no longer referenced by any receipt."""
    with _connection(path) as conn, conn:
        _checked_connection(conn)
        cursor = conn.execute("DELETE FROM receipts WHERE id = ?", (receipt_id,))
        if cursor.rowcount == 0:
            raise KeyError("Receipt not found")
        conn.execute("DELETE FROM image_blobs WHERE NOT EXISTS "
                     "(SELECT 1 FROM receipt_images WHERE receipt_images.sha256 = image_blobs.sha256)")
