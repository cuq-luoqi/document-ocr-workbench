"""Stable document and image identifiers for region-mode outputs."""
from __future__ import annotations

import hashlib
import re
import unicodedata
from pathlib import Path


def document_id(source_name: str, source_bytes: bytes) -> str:
    """A readable source stem plus a content fingerprint; never a job UUID."""
    name = Path(source_name.replace("\\", "/").rsplit("/", 1)[-1]).stem
    stem = unicodedata.normalize("NFC", name)
    stem = re.sub(r"[^\w.-]+", "_", stem, flags=re.UNICODE).strip("._-")[:32].rstrip("._-")
    return f"D-{stem or 'document'}-{hashlib.sha256(source_bytes).hexdigest()[:12]}"


def image_id(doc_id: str, page: int, image_index: int) -> str:
    if not re.fullmatch(r"D-[\w.-]+-[0-9a-f]{12}", doc_id, flags=re.UNICODE):
        raise ValueError("invalid document ID")
    if page < 1 or image_index < 1:
        raise ValueError("page and image_index are one-based")
    return f"{doc_id}-P{page:04d}-I{image_index:03d}"


def valid_image_filename(filename: str) -> bool:
    return bool(re.fullmatch(r"D-[\w.-]+-[0-9a-f]{12}-P\d{4,}-I\d{3,}\.png", filename, flags=re.UNICODE))
