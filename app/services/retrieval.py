from __future__ import annotations

from pathlib import Path

from app.core.config import get_settings
from app.services.embeddings import embed_query
from app.services.vector_store import VectorStore

# Role hierarchy for the simple internal-vs-public access story.
ROLE_RANK = {"public": 0, "internal": 1}

_store: VectorStore | None = None


def role_allows(user_role: str, chunk_role: str) -> bool:
    return ROLE_RANK.get(user_role, 0) >= ROLE_RANK.get(chunk_role, 0)


def index_exists() -> bool:
    settings = get_settings()
    return Path(settings.index_path).exists() and Path(settings.chunks_path).exists()


def get_store() -> VectorStore:
    global _store
    if _store is None:
        settings = get_settings()
        _store = VectorStore.load(settings.index_path, settings.chunks_path)
    return _store


def reset_store_cache() -> None:
    global _store
    _store = None


def retrieve(question: str, top_k: int, user_role: str) -> list[tuple[dict, float]]:
    settings = get_settings()
    store = get_store()
    # Over-fetch, then apply the role gate, then trim — so filtering never
    # starves the result set.
    results = store.search(embed_query(question), top_k * 4)
    if settings.role_gate_enabled:
        results = [
            (chunk, score)
            for chunk, score in results
            if role_allows(user_role, chunk.get("minimum_role", "public"))
        ]
    return results[:top_k]
