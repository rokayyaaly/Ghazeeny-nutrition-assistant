"""Document ingestion: bytes + filename -> clean, page-aware text.

Supported: PDF (via `pypdf`), TXT and Markdown. Anything else, and any file that
is empty, corrupt, encrypted, binary or has no extractable text, raises
`IngestError` with a message that is safe to show directly on the Knowledge Base
screen.
"""
from __future__ import annotations

import io
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import PurePath

from knowledge_base.text_utils import normalize_text

SUPPORTED_TYPES = {".pdf": "pdf", ".txt": "txt", ".md": "txt", ".markdown": "txt"}
MAX_FILE_BYTES = 100 * 1024 * 1024
_HEADER_FOOTER_MIN_PAGES = 5
_HEADER_FOOTER_EDGE_LINES = 2
_HEADER_FOOTER_MAX_CHARS = 120


class IngestError(Exception):
    """The file cannot be indexed. str(e) is user-presentable."""


@dataclass
class ExtractedPage:
    page: int | None          # 1-based page number; None for plain text
    text: str                 # normalised text of the page


@dataclass
class ExtractedDocument:
    name: str
    source_type: str          # "pdf" | "txt"
    pages: list[ExtractedPage]
    warnings: list[str] = field(default_factory=list)

    @property
    def num_chars(self) -> int:
        return sum(len(p.text) for p in self.pages)


def safe_name(name: str) -> str:
    """Base filename only (no directories), bounded length."""
    base = PurePath((name or "").replace("\\", "/")).name.strip()
    return base[:200] or "document"


def source_type_of(name: str) -> str:
    return SUPPORTED_TYPES.get(PurePath(name).suffix.lower(), "unknown")


def extract_document(name: str, data: bytes) -> ExtractedDocument:
    """Extract normalised, page-aware text from an uploaded file."""
    name = safe_name(name)
    ext = PurePath(name).suffix.lower()
    if ext not in SUPPORTED_TYPES:
        shown = ext or "(no extension)"
        raise IngestError(f"Unsupported file type {shown}. Upload a PDF or TXT file.")
    if not data:
        raise IngestError("The file is empty (0 bytes).")
    if len(data) > MAX_FILE_BYTES:
        raise IngestError(f"The file is too large ({len(data) // (1024 * 1024)} MB; "
                          f"the limit is {MAX_FILE_BYTES // (1024 * 1024)} MB).")

    kind = SUPPORTED_TYPES[ext]
    warnings: list[str] = []
    if kind == "pdf":
        raw_pages = _extract_pdf(data, warnings)
    else:
        raw_pages = _extract_text(data, warnings)

    pages = [ExtractedPage(page=p, text=normalize_text(t)) for p, t in raw_pages]
    pages = [p for p in pages if p.text]
    if not pages:
        if kind == "pdf":
            raise IngestError("No extractable text found. The PDF may be a scan or "
                              "images only (OCR is not supported).")
        raise IngestError("The file contains no readable text.")
    return ExtractedDocument(name=name, source_type=kind, pages=pages, warnings=warnings)


# ---------------------------------------------------------------------- TXT

def _extract_text(data: bytes, warnings: list[str]) -> list[tuple[int | None, str]]:
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        text = data.decode("utf-16", errors="replace")
    else:
        if b"\x00" in data[:8192]:
            raise IngestError("This looks like a binary file, not text.")
        try:
            text = data.decode("utf-8-sig")
        except UnicodeDecodeError:
            try:
                text = data.decode("cp1252")
            except UnicodeDecodeError:
                text = data.decode("latin-1")
            warnings.append("File is not valid UTF-8; decoded as Windows-1252, "
                            "so some characters may be wrong.")
    return [(None, text)]


# ---------------------------------------------------------------------- PDF

def _extract_pdf(data: bytes, warnings: list[str]) -> list[tuple[int | None, str]]:
    if b"%PDF-" not in data[:1024]:
        raise IngestError("This is not a valid PDF file (missing PDF header).")
    try:
        from pypdf import PdfReader
    except ImportError as e:
        raise IngestError("PDF support needs the 'pypdf' package: pip install pypdf") from e

    try:
        reader = PdfReader(io.BytesIO(data), strict=False)
        if reader.is_encrypted:
            try:
                opened = reader.decrypt("")
            except Exception as e:
                raise IngestError("The PDF is encrypted and could not be opened.") from e
            if not opened:
                raise IngestError("The PDF is password-protected.")
        num_pages = len(reader.pages)
    except IngestError:
        raise
    except Exception as e:
        raise IngestError(f"The PDF could not be read ({type(e).__name__}: {e}).") from e
    if num_pages == 0:
        raise IngestError("The PDF has no pages.")

    texts: list[str] = []
    failed = 0
    for index in range(num_pages):
        try:
            texts.append(reader.pages[index].extract_text() or "")
        except Exception:
            texts.append("")
            failed += 1
    if failed:
        warnings.append(f"Text could not be extracted from {failed} of {num_pages} page(s).")

    texts, removed = _strip_running_headers_footers(texts)
    if removed:
        warnings.append(f"Removed {removed} repeated header/footer/page-number line(s).")
    empty = sum(1 for t in texts if not t.strip())
    if empty and empty < num_pages:
        warnings.append(f"{empty} page(s) had no text (images only?) and were skipped.")
    return [(i + 1, t) for i, t in enumerate(texts)]


def _line_key(line: str) -> str:
    """Digits collapsed, so "Page 12" and "Page 13" count as the same footer."""
    return re.sub(r"\d+", "#", line.strip().lower())


def _edge_line_indexes(lines: list[str]) -> list[int]:
    non_empty = [i for i, ln in enumerate(lines) if ln.strip()]
    n = _HEADER_FOOTER_EDGE_LINES
    return sorted(set(non_empty[:n]) | set(non_empty[-n:]))


def _strip_running_headers_footers(pages: list[str]) -> tuple[list[str], int]:
    """Remove lines that repeat in the first/last lines of at least half the
    pages (running headers, footers, page numbers). They are noise for retrieval
    and would be matched by every chunk of a chapter. Conservative on purpose:
    only the first/last two non-empty lines of a page are ever considered."""
    text_pages = [p for p in pages if p.strip()]
    if len(text_pages) < _HEADER_FOOTER_MIN_PAGES:
        return pages, 0

    per_page_keys: list[set[str]] = []
    split = [p.split("\n") for p in pages]
    for lines in split:
        keys = {_line_key(lines[i]) for i in _edge_line_indexes(lines)}
        per_page_keys.append({k for k in keys if k and len(k) <= _HEADER_FOOTER_MAX_CHARS})
    counts = Counter(k for keys in per_page_keys for k in keys)
    threshold = max(3, math.ceil(0.5 * len(text_pages)))
    repeated = {k for k, c in counts.items() if c >= threshold}
    if not repeated:
        return pages, 0

    removed = 0
    cleaned: list[str] = []
    for lines in split:
        drop = {i for i in _edge_line_indexes(lines) if _line_key(lines[i]) in repeated}
        removed += len(drop)
        cleaned.append("\n".join(ln for i, ln in enumerate(lines) if i not in drop))
    return cleaned, removed
