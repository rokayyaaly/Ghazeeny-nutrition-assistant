"""The knowledge base: documents -> chunks -> vectors + BM25 -> ranked search.

This is the single object the GUI (Screens 1 and 5), the Retriever agent, the
Verifier (citation checks) and the Evaluation code talk to.

    kb = KnowledgeBase()                           # loads ./data if it exists
    result = kb.add_document("Ch06 Proteins.pdf")  # AddResult; never raises for bad files
    kb.list_documents(); kb.stats()
    kb.search("sources of protein", top_k=5, mode="hybrid")
    kb.update_settings({"chunk_size": "600", "overlap": "100"})   # rebuilds if chunking changed
    kb.remove_document(doc_id)

On-disk layout (everything is local, under `data_dir`):

    settings.json            retrieval settings
    index/manifest.json      embedder name, chunking used, document table
    index/chunks.jsonl       one record per chunk (id, doc, page, text)
    index/vectors.npy        float32 matrix, row i belongs to chunk i
    docs/<doc_id>/pages.json extracted text per page (lets us re-chunk without the original)

Concurrency model
    Writers (add / remove / rebuild / update_settings) are serialised by a lock and
    publish a brand-new immutable snapshot at the end. Readers (search, list, stats)
    just read the current snapshot, so a search never sees a half-updated index and
    never blocks behind a slow upload.

Chunk IDs look like `d1a2b3c4d5-0007` (document hash + chunk number). They are
stable for a given document and chunking, easy for an LLM to copy into a citation,
and `CHUNK_ID_RE` finds them in generated text. Re-chunking (a settings change)
reassigns them.
"""
from __future__ import annotations

import hashlib
import logging
import numbers
import os
import re
import shutil
import threading
from collections import OrderedDict
from dataclasses import dataclass, field, fields, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from core.state import Chunk
from knowledge_base.bm25 import BM25Index
from knowledge_base.chunking import chunk_pages
from knowledge_base.embeddings import Embedder, EmbedderError, EmbedderUnavailable, build_embedder
from knowledge_base.ingest import (ExtractedPage, IngestError, extract_document, safe_name,
                                   source_type_of)
from knowledge_base.settings import MODES, TOP_K_RANGE, RetrievalSettings
from knowledge_base.similarity import (cosine_similarity, reciprocal_rank_fusion,
                                       top_k_indices, weighted_fusion)
from knowledge_base.storage import (read_json, read_jsonl, read_npy, write_json, write_jsonl,
                                    write_npy)
from knowledge_base.text_utils import analyze, clean_query

log = logging.getLogger(__name__)

CHUNK_ID_RE = re.compile(r"\bd[0-9a-f]{8,16}-\d{4,}\b")
MAX_QUERY_CHARS = 2000
QUERY_CACHE_SIZE = 256
EMBED_BATCH = 64
FORMAT_VERSION = 1

ProgressFn = Callable[[str, int, int], None]   # (stage, done, total)


def default_data_dir() -> Path:
    env = os.getenv("KB_DATA_DIR")
    return Path(env) if env else Path(__file__).resolve().parent.parent / "data"


def make_chunk_id(doc_id: str, ordinal: int) -> str:
    return f"{doc_id}-{ordinal:04d}"


# ================================================================ public types

@dataclass
class DocumentInfo:
    doc_id: str
    name: str
    source_type: str                 # "pdf" | "txt" | "unknown"
    status: str                      # "indexed" | "failed"
    num_chunks: int = 0
    num_pages: int = 0
    num_chars: int = 0
    size_bytes: int = 0
    content_hash: str = ""
    added_at: str = ""
    error: str | None = None         # why it failed (shown on the Knowledge Base screen)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "DocumentInfo":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in known})


@dataclass
class AddResult:
    ok: bool
    doc: DocumentInfo | None
    message: str
    duplicate: bool = False          # True: identical content was already indexed

    def to_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "duplicate": self.duplicate, "message": self.message,
                "doc": self.doc.to_dict() if self.doc else None}


@dataclass
class IndexStats:
    num_documents: int               # successfully indexed documents
    num_failed: int                  # uploads that failed (listed with their error)
    num_chunks: int
    status: str                      # "empty" | "ready" | "needs_rebuild"
    needs_rebuild_reason: str | None
    embedder: str | None             # name of the embedder in use right now
    embedder_error: str | None       # why there is none, if so
    built_with_embedder: str | None  # embedder that produced the stored vectors
    embedding_dim: int | None
    chunk_size: int                  # chunking the stored index was built with
    overlap: int
    semantic_ready: bool             # can semantic / hybrid search run right now?
    warnings: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {f.name: getattr(self, f.name) for f in fields(self)}


@dataclass
class SearchHit:
    chunk: Chunk                     # chunk.score is the final ranking score in [0, 1]
    page_end: int | None = None
    semantic_score: float | None = None   # raw cosine similarity (None if not computed)
    keyword_score: float | None = None    # BM25 normalised to [0, 1) (None if not computed)
    semantic_rank: int | None = None      # 1-based rank in the semantic list, if present
    keyword_rank: int | None = None

    @property
    def page_label(self) -> str | None:
        if self.chunk.page is None:
            return None
        if self.page_end is None or self.page_end == self.chunk.page:
            return str(self.chunk.page)
        return f"{self.chunk.page}\u2013{self.page_end}"

    def to_dict(self, include_text: bool = True) -> dict[str, Any]:
        c = self.chunk
        d: dict[str, Any] = {
            "chunk_id": c.chunk_id, "doc_id": c.doc_id, "doc_name": c.doc_name,
            "page": c.page, "page_end": self.page_end, "page_label": self.page_label,
            "score": c.score, "semantic_score": self.semantic_score,
            "keyword_score": self.keyword_score,
            "semantic_rank": self.semantic_rank, "keyword_rank": self.keyword_rank,
        }
        if include_text:
            d["text"] = c.text
        return d


@dataclass
class SearchResult:
    query: str
    hits: list[SearchHit]
    requested_mode: str
    mode: str                        # mode actually used (differs when degraded)
    top_k: int
    degraded: bool = False           # semantic part was unavailable; fell back to keyword
    note: str | None = None
    index_empty: bool = False        # no chunks at all (nothing indexed / needs rebuild)

    def to_dict(self, include_text: bool = True) -> dict[str, Any]:
        return {"query": self.query, "requested_mode": self.requested_mode, "mode": self.mode,
                "top_k": self.top_k, "degraded": self.degraded, "note": self.note,
                "index_empty": self.index_empty,
                "hits": [h.to_dict(include_text) for h in self.hits]}


@dataclass
class SettingsUpdate:
    settings: RetrievalSettings
    rebuilt: bool                    # True when the index was rebuilt because chunking changed
    stats: IndexStats
    message: str


# ============================================================= internal types

@dataclass(frozen=True)
class _ChunkRecord:
    chunk_id: str
    doc_id: str
    doc_name: str
    page: int | None
    page_end: int | None
    ordinal: int
    text: str
    tokens: tuple[str, ...] = ()     # analysed terms for BM25; recomputed on load, not saved

    def as_row(self) -> dict[str, Any]:
        return {"chunk_id": self.chunk_id, "doc_id": self.doc_id, "doc_name": self.doc_name,
                "page": self.page, "page_end": self.page_end, "ordinal": self.ordinal,
                "text": self.text}

    def to_chunk(self, score: float = 0.0) -> Chunk:
        return Chunk(chunk_id=self.chunk_id, doc_id=self.doc_id, doc_name=self.doc_name,
                     page=self.page, text=self.text, score=score)


@dataclass(frozen=True)
class _Snapshot:
    """An immutable, internally consistent view of the whole index."""
    docs: Mapping[str, DocumentInfo]
    records: tuple[_ChunkRecord, ...]
    vectors: np.ndarray                    # (n_chunks, dim) float32; (0, 0) when empty
    norms: np.ndarray                      # (n_chunks,)
    bm25: BM25Index
    id_to_pos: Mapping[str, int]
    built_embedder: str | None
    built_chunk_size: int
    built_overlap: int
    reason: str | None = None              # set when files on disk were inconsistent


def _make_snapshot(docs: Mapping[str, DocumentInfo], records: Sequence[_ChunkRecord],
                   vectors: np.ndarray, built_embedder: str | None, chunk_size: int,
                   overlap: int, reason: str | None = None) -> _Snapshot:
    records = tuple(records)
    vectors = np.asarray(vectors, dtype=np.float32)
    if not records or vectors.ndim != 2:
        vectors = np.zeros((0, 0), dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1) if len(records) else np.zeros(0, dtype=np.float32)
    return _Snapshot(
        docs=dict(docs), records=records, vectors=vectors, norms=norms.astype(np.float32),
        bm25=BM25Index.build([r.tokens for r in records]),
        id_to_pos={r.chunk_id: i for i, r in enumerate(records)},
        built_embedder=built_embedder, built_chunk_size=chunk_size,
        built_overlap=overlap, reason=reason)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ================================================================ KnowledgeBase

class KnowledgeBase:
    def __init__(self, data_dir: str | os.PathLike | None = None,
                 embedder: Embedder | None = None,
                 settings: RetrievalSettings | None = None):
        """
        data_dir   where everything is stored (default: $KB_DATA_DIR or ./data)
        embedder   any object with name/dim/embed_documents/embed_queries. By default
                   `build_embedder()` chooses a pretrained model from the environment.
                   If none is available the KB still starts (so the GUI can explain the
                   problem); uploads and semantic search then report `embedder_error`.
        settings   overrides the saved settings (mainly for tests)
        """
        self.data_dir = Path(data_dir) if data_dir else default_data_dir()
        self.warnings: list[str] = []
        self._write_lock = threading.RLock()
        self._cache: OrderedDict[tuple[str, str], np.ndarray] = OrderedDict()
        self._cache_lock = threading.Lock()

        self._embedder: Embedder | None = None
        self.embedder_error: str | None = None
        if embedder is not None:
            self._embedder = embedder
        else:
            try:
                self._embedder = build_embedder()
            except EmbedderError as e:
                self.embedder_error = str(e)

        self._settings = settings if settings is not None else self._load_settings()
        self._snap = self._load_index()

    # ------------------------------------------------------------------ paths

    @property
    def _index_dir(self) -> Path:
        return self.data_dir / "index"

    def _doc_dir(self, doc_id: str) -> Path:
        return self.data_dir / "docs" / doc_id

    # --------------------------------------------------------------- settings

    @property
    def settings(self) -> RetrievalSettings:
        return self._settings

    @property
    def embedder(self) -> Embedder | None:
        return self._embedder

    def _load_settings(self) -> RetrievalSettings:
        path = self.data_dir / "settings.json"
        if not path.exists():
            return RetrievalSettings()
        try:
            return RetrievalSettings.from_dict(read_json(path))
        except Exception as e:
            self.warnings.append(f"Saved settings were invalid and were reset to defaults ({e}).")
            return RetrievalSettings()

    def update_settings(self, new: RetrievalSettings | Mapping[str, Any],
                        on_progress: ProgressFn | None = None) -> SettingsUpdate:
        """Apply new settings. A mapping may hold raw GUI strings (see
        RetrievalSettings.from_inputs; raises SettingsError listing every bad field).
        Changing chunk size or overlap rebuilds the index; if that fails (for example
        the embedder is unreachable) the old settings and index stay in force and the
        error is raised."""
        if not isinstance(new, RetrievalSettings):
            new = RetrievalSettings.from_inputs(new, base=self._settings)
        with self._write_lock:
            old = self._settings
            chunking_changed = new.chunking != old.chunking
            has_docs = any(d.status == "indexed" for d in self._snap.docs.values())
            self._settings = new
            rebuilt = False
            try:
                if chunking_changed and has_docs:
                    self._rebuild_locked(on_progress)
                    rebuilt = True
                write_json(self.data_dir / "settings.json", new.to_dict())
            except Exception:
                self._settings = old
                raise
        stats = self.stats()
        message = ("Settings saved; the index was rebuilt because chunk size/overlap changed."
                   if rebuilt else "Settings saved.")
        return SettingsUpdate(settings=new, rebuilt=rebuilt, stats=stats, message=message)

    # ------------------------------------------------------------ persistence

    def _persist(self, snap: _Snapshot, index_files: bool = True) -> None:
        index = self._index_dir
        index.mkdir(parents=True, exist_ok=True)
        if index_files:
            write_npy(index / "vectors.npy", snap.vectors)
            write_jsonl(index / "chunks.jsonl", (r.as_row() for r in snap.records))
        embedder_name = snap.built_embedder
        write_json(index / "manifest.json", {
            "version": FORMAT_VERSION, "saved_at": _now(), "embedder": embedder_name,
            "chunk_size": snap.built_chunk_size, "overlap": snap.built_overlap,
            "num_chunks": len(snap.records),
            "documents": [d.to_dict() for d in snap.docs.values()],
        })

    def _empty_snapshot(self, reason: str | None = None) -> _Snapshot:
        return _make_snapshot({}, (), np.zeros((0, 0), np.float32), None,
                              self._settings.chunk_size, self._settings.overlap, reason)

    def _load_index(self) -> _Snapshot:
        manifest_path = self._index_dir / "manifest.json"
        if not manifest_path.exists():
            return self._empty_snapshot()
        try:
            manifest = read_json(manifest_path)
            docs = {}
            for raw in manifest.get("documents", []):
                info = DocumentInfo.from_dict(raw)
                docs[info.doc_id] = info
            built_embedder = manifest.get("embedder")
            chunk_size = int(manifest["chunk_size"])
            overlap = int(manifest["overlap"])
            expected = int(manifest.get("num_chunks", 0))
        except Exception as e:
            self.warnings.append(f"The saved index manifest is unreadable ({e}); starting empty.")
            return self._empty_snapshot()

        try:
            rows = list(read_jsonl(self._index_dir / "chunks.jsonl")) if expected else []
            vectors = read_npy(self._index_dir / "vectors.npy") if expected else np.zeros((0, 0))
            records = [_ChunkRecord(chunk_id=r["chunk_id"], doc_id=r["doc_id"],
                                    doc_name=r["doc_name"], page=r.get("page"),
                                    page_end=r.get("page_end"), ordinal=int(r["ordinal"]),
                                    text=r["text"], tokens=tuple(analyze(r["text"])))
                       for r in rows]
            if len(records) != expected or (expected and (vectors.ndim != 2
                                                          or vectors.shape[0] != expected)):
                raise ValueError(f"{len(records)} chunks and "
                                 f"{vectors.shape[0] if vectors.ndim else 0} vectors "
                                 f"but the manifest says {expected}")
            if expected and not np.all(np.isfinite(vectors)):
                raise ValueError("vectors contain NaN or infinity")
        except Exception as e:
            reason = f"The saved index files are missing or inconsistent ({e}); rebuild required."
            self.warnings.append(reason)
            return _make_snapshot(docs, (), np.zeros((0, 0), np.float32), built_embedder,
                                  chunk_size, overlap, reason)
        return _make_snapshot(docs, records, vectors, built_embedder, chunk_size, overlap)

    def _save_pages(self, doc_id: str, name: str, source_type: str,
                    pages: Sequence[ExtractedPage]) -> None:
        write_json(self._doc_dir(doc_id) / "pages.json", {
            "name": name, "source_type": source_type,
            "pages": [{"page": p.page, "text": p.text} for p in pages]})

    def _load_pages(self, doc_id: str) -> list[ExtractedPage] | None:
        try:
            data = read_json(self._doc_dir(doc_id) / "pages.json")
            pages = [ExtractedPage(page=p.get("page"), text=str(p["text"])) for p in data["pages"]]
            return pages or None
        except Exception:
            return None

    # --------------------------------------------------------- state queries

    def _rebuild_reason(self, snap: _Snapshot) -> str | None:
        if snap.reason:
            return snap.reason
        if not any(d.status == "indexed" for d in snap.docs.values()):
            return None
        s = self._settings
        if (snap.built_chunk_size, snap.built_overlap) != s.chunking:
            return ("Chunk size/overlap changed since the index was built "
                    f"({snap.built_chunk_size}/{snap.built_overlap} -> {s.chunk_size}/{s.overlap}).")
        if self._embedder is not None and snap.built_embedder != self._embedder.name:
            return (f"The index was built with embedder {snap.built_embedder!r} but the current "
                    f"embedder is {self._embedder.name!r}.")
        return None

    def _semantic_ready(self, snap: _Snapshot) -> tuple[bool, str | None]:
        if self._embedder is None:
            return False, self.embedder_error or "no embedder is configured"
        if not snap.records:
            return False, "the index is empty"
        if snap.vectors.shape[0] != len(snap.records):
            return False, "vectors and chunks are out of sync; rebuild the index"
        if snap.built_embedder != self._embedder.name:
            return False, (f"the index was built with {snap.built_embedder!r}, not the current "
                           f"embedder {self._embedder.name!r}; rebuild the index")
        return True, None

    @property
    def needs_rebuild(self) -> bool:
        return self._rebuild_reason(self._snap) is not None

    def stats(self) -> IndexStats:
        snap = self._snap
        reason = self._rebuild_reason(snap)
        docs = snap.docs.values()
        if reason:
            status = "needs_rebuild"
        elif not snap.records:
            status = "empty"
        else:
            status = "ready"
        ready, _ = self._semantic_ready(snap)
        return IndexStats(
            num_documents=sum(1 for d in docs if d.status == "indexed"),
            num_failed=sum(1 for d in docs if d.status == "failed"),
            num_chunks=len(snap.records), status=status, needs_rebuild_reason=reason,
            embedder=self._embedder.name if self._embedder else None,
            embedder_error=self.embedder_error,
            built_with_embedder=snap.built_embedder,
            embedding_dim=int(snap.vectors.shape[1]) if snap.vectors.size else None,
            chunk_size=snap.built_chunk_size, overlap=snap.built_overlap,
            semantic_ready=ready, warnings=list(self.warnings))

    # ------------------------------------------------------------- documents

    def list_documents(self) -> list[DocumentInfo]:
        return [replace(d, warnings=list(d.warnings)) for d in self._snap.docs.values()]

    def get_document(self, doc_id: str) -> DocumentInfo | None:
        d = self._snap.docs.get(doc_id)
        return replace(d, warnings=list(d.warnings)) if d else None

    def doc_names(self) -> list[str]:
        """Names of the indexed documents. Pass to `router.set_knowledge_base(...)`
        whenever documents are added or removed."""
        seen: dict[str, None] = {}
        for d in self._snap.docs.values():
            if d.status == "indexed":
                seen.setdefault(d.name, None)
        return list(seen)

    def get_chunks(self, doc_id: str | None = None, offset: int = 0,
                   limit: int | None = None) -> list[Chunk]:
        """Chunks of one document (or all), in document order, for the inspect view."""
        records = [r for r in self._snap.records if doc_id is None or r.doc_id == doc_id]
        end = None if limit is None else offset + limit
        return [r.to_chunk() for r in records[offset:end]]

    def get_chunk(self, chunk_id: str) -> Chunk | None:
        """Look a chunk up by the ID used in citations (None if it does not exist)."""
        snap = self._snap
        pos = snap.id_to_pos.get((chunk_id or "").strip().strip("[]() .,;:"))
        return None if pos is None else snap.records[pos].to_chunk()

    def has_chunk(self, chunk_id: str) -> bool:
        return self.get_chunk(chunk_id) is not None

    @staticmethod
    def _progress(callback: ProgressFn | None, stage: str, done: int, total: int) -> None:
        if callback is not None:
            try:
                callback(stage, done, total)
            except Exception:                    # a broken progress bar must not break indexing
                log.exception("progress callback failed")

    def _require_embedder(self) -> Embedder:
        if self._embedder is None:
            raise EmbedderUnavailable(self.embedder_error or "No embedding model is configured.")
        return self._embedder

    def _embed_documents(self, texts: Sequence[str],
                         on_progress: ProgressFn | None = None) -> np.ndarray:
        embedder = self._require_embedder()
        total = len(texts)
        parts: list[np.ndarray] = []
        for start in range(0, total, EMBED_BATCH):
            batch = list(texts[start:start + EMBED_BATCH])
            try:
                vecs = np.asarray(embedder.embed_documents(batch), dtype=np.float32)
            except EmbedderError:
                raise
            except Exception as e:
                raise EmbedderError(f"Embedding failed: {e}") from e
            if vecs.ndim != 2 or vecs.shape[0] != len(batch):
                raise EmbedderError("The embedder returned the wrong number of vectors.")
            if not np.all(np.isfinite(vecs)):
                raise EmbedderError("The embedder returned NaN or infinite values.")
            parts.append(vecs)
            self._progress(on_progress, "embedding", min(start + EMBED_BATCH, total), total)
        if not parts:
            return np.zeros((0, 0), dtype=np.float32)
        try:
            return np.concatenate(parts)
        except ValueError as e:
            raise EmbedderError(f"The embedder returned inconsistent dimensions: {e}") from e

    def _records_for(self, doc_id: str, name: str, pages: Sequence[ExtractedPage]
                     ) -> list[_ChunkRecord]:
        s = self._settings
        return [_ChunkRecord(chunk_id=make_chunk_id(doc_id, c.ordinal), doc_id=doc_id,
                             doc_name=name, page=c.page, page_end=c.page_end,
                             ordinal=c.ordinal, text=c.text, tokens=tuple(analyze(c.text)))
                for c in chunk_pages(pages, s.chunk_size, s.overlap)]

    @staticmethod
    def _new_doc_id(sha: str, docs: Mapping[str, DocumentInfo]) -> str:
        for n in range(8, 17):
            candidate = "d" + sha[:n]
            if candidate not in docs or docs[candidate].content_hash == sha:
                return candidate
        return "d" + sha[:16]

    def add_document(self, source: str | os.PathLike | bytes,
                     name: str | None = None,
                     on_progress: ProgressFn | None = None) -> AddResult:
        """Ingest, chunk, embed and index one file.

        `source` is a file path, or the raw bytes of an upload together with its
        `name` (e.g. Streamlit's `uploaded.getvalue()` and `uploaded.name`).
        Bad files never raise: the result has ok=False and a displayable message,
        and the failed upload is listed with status "failed". Adding is
        all-or-nothing, so an embedding error leaves the index untouched.
        Uploading identical content again returns the existing document
        (duplicate=True) instead of indexing it twice."""
        try:
            if isinstance(source, (bytes, bytearray)):
                data = bytes(source)
                display = safe_name(name or "upload")
            else:
                path = Path(source)
                data = path.read_bytes()
                display = safe_name(name or path.name)
        except OSError as e:
            return AddResult(ok=False, doc=None, message=f"Could not read the file: {e}")
        with self._write_lock:
            return self._add_locked(data, display, on_progress)

    def add_documents(self, sources: Sequence[str | os.PathLike],
                      on_progress: ProgressFn | None = None) -> list[AddResult]:
        return [self.add_document(s, on_progress=on_progress) for s in sources]

    def _add_locked(self, data: bytes, name: str, on_progress: ProgressFn | None) -> AddResult:
        sha = hashlib.sha256(data).hexdigest()
        snap = self._snap
        existing = next((d for d in snap.docs.values() if d.content_hash == sha), None)
        if existing is not None and existing.status == "indexed":
            return AddResult(ok=True, duplicate=True, doc=replace(existing),
                             message=f"'{existing.name}' is already indexed (identical content).")

        doc_id = existing.doc_id if existing else self._new_doc_id(sha, snap.docs)
        info = DocumentInfo(doc_id=doc_id, name=name, source_type=source_type_of(name),
                            status="failed", size_bytes=len(data), content_hash=sha,
                            added_at=_now())
        pages_saved = False
        try:
            self._progress(on_progress, "extracting", 0, 1)
            extracted = extract_document(name, data)
            info.source_type = extracted.source_type
            info.warnings = list(extracted.warnings)
            records = self._records_for(doc_id, name, extracted.pages)
            if not records:
                raise IngestError("The file contains no readable text.")

            if self._rebuild_reason(snap):
                snap = self._rebuild_locked(on_progress)      # bring the index up to date first
            vectors = self._embed_documents([r.text for r in records], on_progress)
            if snap.records and vectors.shape[1] != snap.vectors.shape[1]:
                raise EmbedderError("The embedding dimension does not match the existing index; "
                                    "rebuild the index.")

            self._progress(on_progress, "saving", 0, 1)
            self._save_pages(doc_id, name, extracted.source_type, extracted.pages)
            pages_saved = True
            info.status, info.error = "indexed", None
            info.num_chunks = len(records)
            info.num_pages = len(extracted.pages)
            info.num_chars = extracted.num_chars

            docs = dict(snap.docs)
            docs[doc_id] = info
            all_records = snap.records + tuple(records)
            all_vectors = np.concatenate([snap.vectors, vectors]) if snap.records else vectors
            new_snap = _make_snapshot(docs, all_records, all_vectors, self._embedder.name,
                                      self._settings.chunk_size, self._settings.overlap)
            self._persist(new_snap)
            self._snap = new_snap
            self._progress(on_progress, "saving", 1, 1)
            return AddResult(ok=True, doc=replace(info),
                             message=f"Indexed '{name}': {info.num_chunks} chunks "
                                     f"from {info.num_pages} page(s).")
        except IngestError as e:
            info.error = str(e)
        except EmbedderError as e:
            info.error = f"Embedding failed: {e}"
        except Exception as e:                                   # disk full, bug...
            log.exception("indexing %s failed", name)
            info.error = f"Unexpected error while indexing: {type(e).__name__}: {e}"
        if pages_saved:
            shutil.rmtree(self._doc_dir(doc_id), ignore_errors=True)
        info.status, info.num_chunks = "failed", 0
        failed_docs = dict(self._snap.docs)
        failed_docs[doc_id] = info
        failed_snap = replace(self._snap, docs=failed_docs)
        try:
            self._persist(failed_snap, index_files=False)
        except Exception:
            log.exception("could not record failed upload")
        self._snap = failed_snap
        return AddResult(ok=False, doc=replace(info), message=info.error or "Indexing failed.")

    def remove_document(self, doc_id: str) -> bool:
        """Delete a document and every one of its chunks and vectors. Returns False
        if the ID is unknown."""
        with self._write_lock:
            snap = self._snap
            if doc_id not in snap.docs:
                return False
            keep = [i for i, r in enumerate(snap.records) if r.doc_id != doc_id]
            records = [snap.records[i] for i in keep]
            vectors = snap.vectors[np.asarray(keep, dtype=np.int64)] if records else snap.vectors[:0]
            docs = {k: v for k, v in snap.docs.items() if k != doc_id}
            built = snap.built_embedder if records else (
                self._embedder.name if self._embedder else None)
            new_snap = _make_snapshot(docs, records, vectors, built,
                                      self._settings.chunk_size if not records else snap.built_chunk_size,
                                      self._settings.overlap if not records else snap.built_overlap,
                                      snap.reason if records else None)
            self._persist(new_snap)
            self._snap = new_snap
            shutil.rmtree(self._doc_dir(doc_id), ignore_errors=True)
            return True

    def clear(self) -> int:
        """Remove every document. Returns how many were removed."""
        with self._write_lock:
            ids = list(self._snap.docs)
            for doc_id in ids:
                self.remove_document(doc_id)
            return len(ids)

    # --------------------------------------------------------------- rebuild

    def rebuild_index(self, on_progress: ProgressFn | None = None) -> IndexStats:
        """Re-chunk every indexed document from its stored text with the current
        settings and re-embed everything with the current embedder. All-or-nothing:
        if embedding fails the previous index stays in place and the error is raised."""
        with self._write_lock:
            self._rebuild_locked(on_progress)
        return self.stats()

    def _rebuild_locked(self, on_progress: ProgressFn | None = None) -> _Snapshot:
        embedder = self._require_embedder()
        snap = self._snap
        docs = dict(snap.docs)
        records: list[_ChunkRecord] = []
        total = len(docs)
        for n, (doc_id, info) in enumerate(snap.docs.items(), start=1):
            self._progress(on_progress, "chunking", n, total)
            if info.status != "indexed":
                continue
            pages = self._load_pages(doc_id)
            if pages is None:
                docs[doc_id] = replace(info, status="failed", num_chunks=0, error=(
                    "The stored text for this document is missing or unreadable; "
                    "remove it and upload the file again."))
                continue
            recs = self._records_for(doc_id, info.name, pages)
            docs[doc_id] = replace(info, num_chunks=len(recs), error=None)
            records.extend(recs)

        vectors = (self._embed_documents([r.text for r in records], on_progress)
                   if records else np.zeros((0, 0), dtype=np.float32))
        new_snap = _make_snapshot(docs, records, vectors, embedder.name,
                                  self._settings.chunk_size, self._settings.overlap)
        self._persist(new_snap)
        self._snap = new_snap
        return new_snap

    # ---------------------------------------------------------------- search

    def _resolve_search_args(self, top_k: int | None, mode: str | None) -> tuple[int, str]:
        s = self._settings
        k = s.top_k if top_k is None else top_k
        if (isinstance(k, bool) or not isinstance(k, numbers.Integral)
                or not TOP_K_RANGE[0] <= k <= TOP_K_RANGE[1]):
            raise ValueError(f"top_k must be an integer between {TOP_K_RANGE[0]} and {TOP_K_RANGE[1]}")
        k = int(k)
        m = s.mode if mode is None else mode
        m = m.strip().lower() if isinstance(m, str) else m
        if m not in MODES:
            raise ValueError(f"mode must be one of: {', '.join(MODES)}")
        return k, m

    def _embed_queries(self, queries: Sequence[str]) -> dict[str, np.ndarray]:
        """Embed queries, reusing a small LRU cache (retries and the evaluation run the
        same question many times)."""
        embedder = self._require_embedder()
        found: dict[str, np.ndarray] = {}
        missing: list[str] = []
        with self._cache_lock:
            for q in dict.fromkeys(queries):
                key = (embedder.name, q)
                if key in self._cache:
                    self._cache.move_to_end(key)
                    found[q] = self._cache[key]
                else:
                    missing.append(q)
        if missing:
            try:
                vecs = np.asarray(embedder.embed_queries(missing), dtype=np.float32)
            except EmbedderError:
                raise
            except Exception as e:
                raise EmbedderError(f"Query embedding failed: {e}") from e
            if vecs.ndim != 2 or vecs.shape[0] != len(missing):
                raise EmbedderError("The embedder returned the wrong number of query vectors.")
            with self._cache_lock:
                for q, v in zip(missing, vecs):
                    found[q] = v
                    self._cache[(embedder.name, q)] = v
                while len(self._cache) > QUERY_CACHE_SIZE:
                    self._cache.popitem(last=False)
        return found

    def search(self, query: str, top_k: int | None = None, mode: str | None = None) -> SearchResult:
        return self.search_many([query], top_k=top_k, mode=mode)[0]

    def search_many(self, queries: Sequence[str], top_k: int | None = None,
                    mode: str | None = None) -> list[SearchResult]:
        """Search several queries at once (one embedding call for all of them).

        `top_k` / `mode` default to the current settings. Returns one SearchResult per
        query, in order. If semantic search cannot run (no embedder, stale index,
        embedding error) the search is answered by keyword search instead and the
        result says so (`degraded=True`, `note`) rather than failing."""
        k, requested = self._resolve_search_args(top_k, mode)
        snap = self._snap
        settings = self._settings
        cleaned = [clean_query(q)[:MAX_QUERY_CHARS] for q in queries]

        if not snap.records:
            note = self._rebuild_reason(snap) or "The knowledge base has no indexed chunks."
            return [SearchResult(query=q, hits=[], requested_mode=requested, mode=requested,
                                 top_k=k, index_empty=True, note=note) for q in cleaned]

        effective, degraded, note = requested, False, None
        vectors_by_query: dict[str, np.ndarray] = {}
        if requested in ("semantic", "hybrid"):
            ready, why = self._semantic_ready(snap)
            if ready:
                try:
                    vectors_by_query = self._embed_queries([q for q in cleaned if q])
                except EmbedderError as e:
                    ready, why = False, str(e)
            if not ready:
                effective, degraded = "keyword", True
                note = f"Semantic search unavailable ({why}); used keyword search instead."

        results: list[SearchResult] = []
        for q in cleaned:
            if not q:
                results.append(SearchResult(query=q, hits=[], requested_mode=requested,
                                            mode=effective, top_k=k, degraded=degraded,
                                            note="The query is empty."))
                continue
            mode_used, q_degraded, q_note = effective, degraded, note
            try:
                hits = self._rank(snap, q, vectors_by_query.get(q), k, mode_used, settings)
            except ValueError as e:        # e.g. embedding dimension mismatch
                if mode_used == "keyword":
                    raise
                mode_used, q_degraded = "keyword", True
                q_note = f"Semantic search failed ({e}); used keyword search instead."
                hits = self._rank(snap, q, None, k, mode_used, settings)
            results.append(SearchResult(query=q, hits=hits, requested_mode=requested,
                                        mode=mode_used, top_k=k, degraded=q_degraded,
                                        note=q_note))
        return results

    def _rank(self, snap: _Snapshot, query: str, qvec: np.ndarray | None, k: int, mode: str,
              s: RetrievalSettings) -> list[SearchHit]:
        n = len(snap.records)
        pool = min(n, max(k * 4, 20))
        sem_full: np.ndarray | None = None
        kw_full: np.ndarray | None = None
        sem_rank: dict[int, int] = {}
        kw_rank: dict[int, int] = {}

        if mode in ("semantic", "hybrid"):
            if qvec is None:
                raise ValueError("no query embedding available")
            sem_full = cosine_similarity(qvec, snap.vectors, norms=snap.norms)
            sem_rank = {int(i): r for r, i in
                        enumerate(top_k_indices(sem_full, pool, min_score=0.0), start=1)}
        if mode in ("keyword", "hybrid"):
            terms = analyze(query)
            raw = snap.bm25.score(terms)
            kw_full = snap.bm25.normalized(raw, terms)
            kw_rank = {int(i): r for r, i in
                       enumerate(top_k_indices(raw, pool, min_score=0.0), start=1)}

        if mode == "semantic":
            assert sem_full is not None
            scores = {i: float(min(max(sem_full[i], 0.0), 1.0)) for i in sem_rank}
        elif mode == "keyword":
            assert kw_full is not None
            scores = {i: float(kw_full[i]) for i in kw_rank}
        else:
            assert sem_full is not None and kw_full is not None
            candidates = set(sem_rank) | set(kw_rank)
            if s.fusion == "rrf":
                fused = reciprocal_rank_fusion([list(sem_rank), list(kw_rank)], k=s.rrf_k)
                best_possible = 2.0 / (s.rrf_k + 1)      # rank 1 in both lists
                scores = {i: min(1.0, fused[i] / best_possible) for i in candidates}
            else:
                scores = weighted_fusion(
                    {i: max(0.0, float(sem_full[i])) for i in candidates},
                    {i: float(kw_full[i]) for i in candidates}, s.alpha)

        def tie_break(i: int) -> tuple[float, float, int]:
            return (-scores[i], -(float(sem_full[i]) if sem_full is not None else 0.0), i)

        hits: list[SearchHit] = []
        for i in sorted(scores, key=tie_break)[:k]:
            rec = snap.records[i]
            hits.append(SearchHit(
                chunk=rec.to_chunk(score=round(float(scores[i]), 6)),
                page_end=rec.page_end,
                semantic_score=None if sem_full is None else round(float(sem_full[i]), 6),
                keyword_score=None if kw_full is None else round(float(kw_full[i]), 6),
                semantic_rank=sem_rank.get(i), keyword_rank=kw_rank.get(i)))
        return hits
