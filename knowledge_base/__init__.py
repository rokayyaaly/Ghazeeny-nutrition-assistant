"""Knowledge base + indexing pipeline (Member 4).

    from knowledge_base import KnowledgeBase, RetrievalSettings

See knowledge_base/knowledge_base.py for the API used by the GUI and the agents.
"""
from knowledge_base.embeddings import (Embedder, EmbedderError, EmbedderUnavailable,
                                       GeminiEmbedder, HashingEmbedder,
                                       SentenceTransformerEmbedder, build_embedder)
from knowledge_base.ingest import IngestError, SUPPORTED_TYPES
from knowledge_base.knowledge_base import (CHUNK_ID_RE, AddResult, DocumentInfo, IndexStats,
                                           KnowledgeBase, SearchHit, SearchResult,
                                           SettingsUpdate, default_data_dir, make_chunk_id)
from knowledge_base.settings import (FUSIONS, MODES, RetrievalSettings, SettingsError,
                                     CHUNK_SIZE_RANGE, TOP_K_RANGE)
from knowledge_base.text_utils import clean_query, query_key

__all__ = [
    "KnowledgeBase", "RetrievalSettings", "SettingsError", "SettingsUpdate",
    "DocumentInfo", "AddResult", "IndexStats", "SearchHit", "SearchResult",
    "IngestError", "SUPPORTED_TYPES",
    "Embedder", "EmbedderError", "EmbedderUnavailable", "build_embedder",
    "HashingEmbedder", "SentenceTransformerEmbedder", "GeminiEmbedder",
    "CHUNK_ID_RE", "make_chunk_id", "default_data_dir", "clean_query", "query_key",
    "MODES", "FUSIONS", "TOP_K_RANGE", "CHUNK_SIZE_RANGE",
]
