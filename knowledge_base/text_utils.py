"""Text helpers shared by ingestion, chunking, BM25 and the Retriever.

No third-party dependencies, so they are easy to unit-test.
"""
from __future__ import annotations

import re
import unicodedata

# ------------------------------------------------------------ normalisation

# Zero-width space, word joiner, BOM and soft hyphen. ZWNJ/ZWJ (U+200C/D) are
# deliberately kept: they are meaningful in Arabic-script languages.
_INVISIBLE_RE = re.compile("[\u200b\u2060\ufeff\u00ad]")
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0e-\x1f\x7f]")
_HYPHEN_BREAK_RE = re.compile(r"(?<=[a-z])-\n(?=[a-z])")      # "nutri-\ntion"
_INLINE_SPACE_RE = re.compile(r"[ \t\u00a0\u2000-\u200a\u202f\u205f\u3000]+")
# A line that starts a bullet / numbered item keeps its own line.
_LIST_START_RE = re.compile(r"^(?:[-*•·▪‣◦►]|\d{1,3}[.)]|\(?[a-zA-Z]\)|[ivxIVX]{1,4}[.)])\s+")


def normalize_text(text: str) -> str:
    """Clean extracted text.

    * Unicode NFKC (turns PDF ligatures such as "ﬁ" into "fi", and Arabic
      presentation forms into plain letters).
    * Drops invisible characters and control characters.
    * Re-joins words hyphenated across a line break.
    * Collapses runs of spaces/tabs.
    * Joins hard-wrapped lines into paragraphs but keeps blank-line paragraph
      breaks and bullet/numbered items on their own lines.
    """
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", text)
    text = _INVISIBLE_RE.sub("", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\f", "\n\n")
    text = _CONTROL_RE.sub("", text)
    text = _HYPHEN_BREAK_RE.sub("", text)

    paragraphs: list[list[str]] = []
    current: list[str] = []
    for raw_line in text.split("\n"):
        line = _INLINE_SPACE_RE.sub(" ", raw_line).strip()
        if not line:
            if current:
                paragraphs.append(current)
                current = []
            continue
        if current and _LIST_START_RE.match(line):
            paragraphs.append(current)       # a list item starts a new block...
            current = [line]
            # ...but is joined with its own wrapped continuation lines below
        else:
            current.append(line)
    if current:
        paragraphs.append(current)

    out: list[str] = []
    for block in paragraphs:
        out.append(" ".join(block))
    # Consecutive list items should stay on adjacent lines, not be split by blank lines.
    text = "\n\n".join(out)
    return _tighten_lists(text)


def _tighten_lists(text: str) -> str:
    parts = text.split("\n\n")
    if len(parts) < 2:
        return text
    merged = [parts[0]]
    for part in parts[1:]:
        if _LIST_START_RE.match(part) and _LIST_START_RE.match(merged[-1].split("\n")[-1]):
            merged[-1] += "\n" + part
        else:
            merged.append(part)
    return "\n\n".join(merged)


# ------------------------------------------------------------- tokenization

STOPWORDS = frozenset("""
a about above after again all also am an and any are as at be because been before being
below between both but by can could did do does doing down during each few for from further
had has have having he her here hers him his how i if in into is it its just me more most
my no nor not of off on once only or other our out over own please same she should so some
such than that the their theirs them then there these they this those through to too under
until up very was we were what when where which while who whom why will with would you your
tell explain describe give show
""".split())

_APOSTROPHE_RE = re.compile(r"(?<=\w)['\u2019](?=\w)")
_WORD_RE = re.compile(r"\w+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    """Lower-case word tokens (letters/digits of any script)."""
    if not text:
        return []
    text = unicodedata.normalize("NFKC", text).lower()
    text = _APOSTROPHE_RE.sub("", text)          # "vitamin's" -> "vitamins"
    return _WORD_RE.findall(text)


def stem(token: str) -> str:
    """A deliberately light, deterministic plural stemmer.

    It only needs to map the query form and the document form of a word to the
    same string ("calories" / "calorie", "vitamins" / "vitamin"); it is applied
    to both sides, so imperfect English is fine. Non-ASCII words are untouched.
    """
    n = len(token)
    if n <= 3 or not token.isascii() or token.isdigit():
        return token
    if token.endswith("ies") and n > 4:
        return token[:-3] + "y"
    if token.endswith("ie") and n > 4:           # calorie -> calory == calories -> calory
        return token[:-2] + "y"
    if token.endswith("sses"):
        return token[:-2]
    if token.endswith(("ss", "us", "is")):
        return token
    if token.endswith(("xes", "zes", "ches", "shes")):
        return token[:-2]
    if token.endswith("s"):
        return token[:-1]
    return token


def analyze(text: str) -> list[str]:
    """Tokenize, drop stopwords, stem. Used for BM25 on both documents and queries."""
    return [stem(t) for t in tokenize(text) if t not in STOPWORDS]


# ------------------------------------------------------------ query helpers

_QUERY_TRIM = "?.! \u061f"


def clean_query(query: str) -> str:
    """Collapse whitespace; the form stored in AgentState.past_queries."""
    return " ".join((query or "").split())


def query_key(query: str) -> str:
    """Canonical key for "is this the same query?" checks (case, spacing and
    trailing punctuation are ignored). Same rule the Planner uses to dedupe."""
    return clean_query(query).casefold().rstrip(_QUERY_TRIM)
