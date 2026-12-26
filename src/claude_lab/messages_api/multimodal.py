"""Images, PDFs and text files as message content, sent inline or uploaded once with the Files API.

The file type is detected from the bytes, not the file name. Documents have citations turned on, so
an answer says which passage each statement comes from.
"""

import base64
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from claude_lab.common.safety import truncate_middle
from claude_lab.errors import InputError
from claude_lab.messages_api.client import Client
from claude_lab.messages_api.resilience import call_with_retry

# The API's limits (10 MB for an image, 128 MB for a whole request) count base64, which is a third larger.
MAX_IMAGE_BYTES = 7_500_000
MAX_PDF_BYTES = 95_000_000
UPLOAD_LIFETIME_S = 3600  # the shortest the API allows: a crash leaves no file behind for long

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
    raise InputError("Not a PNG, JPEG, GIF or WebP image.")


def _b64(data: bytes) -> str:
    return base64.standard_b64encode(data).decode()


def image_block(source: bytes | Path) -> dict[str, Any]:
    data = source if isinstance(source, bytes) else source.read_bytes()
    if len(data) > MAX_IMAGE_BYTES:
        raise InputError(f"Image is {len(data)} bytes; the limit is {MAX_IMAGE_BYTES}.")
    return {"type": "image", "source": {"type": "base64", "media_type": sniff_image_type(data), "data": _b64(data)}}


def image_url_block(url: str) -> dict[str, Any]:
    if not url.startswith("https://"):
        raise InputError("Image URLs must use https.")
    return {"type": "image", "source": {"type": "url", "url": url}}


def pdf_block(source: bytes | Path) -> dict[str, Any]:
    data = source if isinstance(source, bytes) else source.read_bytes()
    if not data.startswith(b"%PDF-"):
        raise InputError("Not a PDF file.")
    if len(data) > MAX_PDF_BYTES:
        raise InputError(f"PDF is {len(data)} bytes; the limit is {MAX_PDF_BYTES}.")
    return {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": _b64(data)}}


def _text(data: bytes, name: str) -> str:
    try:
        return data.decode()
    except UnicodeDecodeError:
        raise InputError(f"{name} is not an image, a PDF or a UTF-8 text file.") from None


def _media_type(data: bytes, name: str) -> str:
    if data.startswith(b"%PDF-"):
        return "application/pdf"
    try:
        return sniff_image_type(data)
    except InputError:
        _text(data, name)
        return "text/plain"


def file_block(path: Path) -> dict[str, Any]:
    """The right content block for a file, with its content inside the request."""
    data = path.read_bytes()
    media_type = _media_type(data, path.name)
    if media_type.startswith("image/"):
        return image_block(data)
    if media_type == "application/pdf":
        block = pdf_block(data)
    else:
        source = {"type": "text", "media_type": "text/plain", "data": _text(data, path.name)}
        block = {"type": "document", "source": source}
    return {**block, "title": path.name, "citations": {"enabled": True}}


@contextmanager
def uploaded(client: Client, path: Path) -> Iterator[dict[str, Any]]:
    """Upload a file and yield a block that points to it, for a file that many requests use. Deleted at the end."""
    data = path.read_bytes()
    media_type = _media_type(data, path.name)
    file: Any = (path.name, data, media_type)
    stored = call_with_retry(lambda: client.files.upload(file=file, expires_in_seconds=UPLOAD_LIFETIME_S))
    source = {"type": "file", "file_id": stored.id}
    try:
        if media_type.startswith("image/"):
            yield {"type": "image", "source": source}
        else:
            yield {"type": "document", "source": source, "title": path.name, "citations": {"enabled": True}}
    finally:
        call_with_retry(lambda: client.files.delete(stored.id))


def citations(message: Any) -> list[str]:
    """One line per cited passage: the document, the page if it has pages, and the quoted text."""
    lines = []
    for block in message.content:
        for c in (block.type == "text" and block.citations) or []:
            if quoted := getattr(c, "cited_text", ""):
                page = getattr(c, "start_page_number", None)
                where = (getattr(c, "document_title", None) or getattr(c, "title", None) or "document") + (
                    f", page {page}" if page else ""
                )
                lines.append(f'{where}: "{truncate_middle(" ".join(quoted.split()), 200)}"')
    return list(dict.fromkeys(lines))


def user_message(question: str, *media: dict[str, Any]) -> dict[str, Any]:
    """Media first, then the question: the model reads the question with the content already in view."""
    return {"role": "user", "content": [*media, {"type": "text", "text": question}]}
