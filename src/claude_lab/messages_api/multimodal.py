"""Images and PDFs as message content. File type is detected from the bytes, not the file name."""

import base64
from pathlib import Path
from typing import Any

MAX_IMAGE_BYTES = 5 * 1024 * 1024
MAX_PDF_BYTES = 32 * 1024 * 1024

_MAGIC = {
    b"\x89PNG\r\n\x1a\n": "image/png",
    b"\xff\xd8\xff": "image/jpeg",
    b"GIF87a": "image/gif",
    b"GIF89a": "image/gif",
}


def sniff_image_type(data: bytes) -> str:
    for magic, media_type in _MAGIC.items():
        if data.startswith(magic):
            return media_type
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    raise ValueError("Not a PNG, JPEG, GIF or WebP image.")


def _b64(data: bytes) -> str:
    return base64.standard_b64encode(data).decode()


def image_block(source: bytes | Path) -> dict[str, Any]:
    data = source if isinstance(source, bytes) else source.read_bytes()
    if len(data) > MAX_IMAGE_BYTES:
        raise ValueError(f"Image is {len(data)} bytes; the limit is {MAX_IMAGE_BYTES}.")
    return {"type": "image", "source": {"type": "base64", "media_type": sniff_image_type(data), "data": _b64(data)}}


def image_url_block(url: str) -> dict[str, Any]:
    if not url.startswith("https://"):
        raise ValueError("Image URLs must use https.")
    return {"type": "image", "source": {"type": "url", "url": url}}


def pdf_block(source: bytes | Path) -> dict[str, Any]:
    data = source if isinstance(source, bytes) else source.read_bytes()
    if not data.startswith(b"%PDF-"):
        raise ValueError("Not a PDF file.")
    if len(data) > MAX_PDF_BYTES:
        raise ValueError(f"PDF is {len(data)} bytes; the limit is {MAX_PDF_BYTES}.")
    return {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": _b64(data)}}


def user_message(question: str, *media: dict[str, Any]) -> dict[str, Any]:
    """Media first, then the question: the model reads the question with the content already in view."""
    return {"role": "user", "content": [*media, {"type": "text", "text": question}]}
