"""Split page-aware text into overlapping chunks that remember their pages.

Design
    * Size is measured in characters (model-independent and easy to explain on
      the Retrieval Settings screen).
    * Chunks prefer to end at a paragraph break, then a sentence end, then a
      word boundary, never mid-word (unless a single "word" is longer than the
      window, e.g. a URL).
    * Consecutive chunks share ~`overlap` characters (snapped to a word start),
      so a fact straddling a boundary is complete in at least one chunk.
    * Pages are joined with a blank line, which makes page breaks the preferred
      cut points and keeps citations page-accurate. A chunk records the page it
      starts on (`page`) and the page it ends on (`page_end`).
    * Always terminates and always makes progress, whatever the input.
"""
from __future__ import annotations

import re
from bisect import bisect_right
from dataclasses import dataclass
from typing import Sequence

from knowledge_base.ingest import ExtractedPage

_SENTENCE_END_RE = re.compile(r"[.!?\u061f][\"')\]\u201d\u2019]*\s")


@dataclass(frozen=True)
class ChunkSpan:
    ordinal: int              # 0-based position inside the document
    text: str
    page: int | None          # page where the chunk starts (None for plain text)
    page_end: int | None      # page where it ends


def _find_break(text: str, start: int, end: int, lowest: int) -> int:
    """Best position in [lowest, end] at which to cut text[start:end]."""
    para = text.rfind("\n\n", lowest, end)
    if para != -1:
        return para
    best = -1
    # endpos is end + 1 so a sentence-ending mark in the window's last cell can
    # still be recognised by the whitespace that follows it.
    for match in _SENTENCE_END_RE.finditer(text, lowest, min(len(text), end + 1)):
        best = match.end()
    if best != -1:
        return min(best, end + 1)
    space = max(text.rfind(" ", lowest, end), text.rfind("\n", lowest, end))
    return space if space != -1 else end


def _snap_to_word_start(text: str, pos: int, limit: int) -> int:
    """Move `pos` forward to the start of the next word (so a chunk never begins mid-word)."""
    if pos <= 0:
        return 0
    if not text[pos - 1].isspace():
        while pos < limit and not text[pos].isspace():
            pos += 1
    while pos < limit and text[pos].isspace():
        pos += 1
    return min(pos, limit)


def chunk_pages(pages: Sequence[ExtractedPage], chunk_size: int = 800, overlap: int = 150,
                min_tail: int | None = None) -> list[ChunkSpan]:
    """Chunk a document. Empty input gives []. Raises ValueError for impossible
    parameters (the GUI validates these earlier via RetrievalSettings)."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be at least 1")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must satisfy 0 <= overlap < chunk_size")
    if min_tail is None:
        min_tail = max(20, chunk_size // 10)

    # Assemble the document text and remember where each page starts.
    parts: list[str] = []
    starts: list[int] = []
    page_numbers: list[int | None] = []
    offset = 0
    for page in pages:
        body = page.text.strip()
        if not body:
            continue
        if parts:
            offset += 2                      # the "\n\n" separator
        starts.append(offset)
        page_numbers.append(page.page)
        parts.append(body)
        offset += len(body)
    text = "\n\n".join(parts)
    n = len(text)
    if n == 0:
        return []

    def page_at(pos: int) -> int | None:
        index = max(0, bisect_right(starts, pos) - 1)
        return page_numbers[index]

    spans: list[ChunkSpan] = []
    start = 0
    while start < n:
        while start < n and text[start].isspace():
            start += 1
        if start >= n:
            break

        end = min(start + chunk_size, n)
        if end < n:
            if n - end <= min_tail:
                end = n                      # absorb a sliver instead of emitting a tiny chunk
            else:
                end = _find_break(text, start, end, start + chunk_size // 2)

        piece = text[start:end].strip()
        if piece:
            spans.append(ChunkSpan(ordinal=len(spans), text=piece,
                                   page=page_at(start),
                                   page_end=page_at(start + len(piece) - 1)))
        if end >= n:
            break

        nxt = _snap_to_word_start(text, end - overlap, end) if overlap else end
        if nxt <= start:                     # progress guarantee
            nxt = end
        start = nxt
    return spans
