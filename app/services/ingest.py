from __future__ import annotations

import logging

from app.core.config import get_settings
from app.services.chunking import chunk_text
from app.services.corpus import download_corpus, load_documents
from app.services.embeddings import embed_texts
from app.services.vector_store import VectorStore

logger = logging.getLogger("eka")


def run_ingest(force: bool = False) -> dict:
    """Download the corpus, chunk + embed it, and persist a FAISS index."""
    settings = get_settings()

    downloaded = download_corpus(force=force)
    logger.info("corpus download complete | new_files=%d", downloaded)

    documents = load_documents()
    if not documents:
        raise RuntimeError("No corpus documents found after download.")

    chunks: list[dict] = []
    for filename, role, text in documents:
        for piece in chunk_text(text, settings.chunk_size, settings.chunk_overlap):
            chunks.append({"text": piece, "source": filename, "minimum_role": role})

    if not chunks:
        raise RuntimeError("Corpus produced no chunks.")

    embeddings = embed_texts([chunk["text"] for chunk in chunks])
    store = VectorStore.build(embeddings, chunks)
    store.save(settings.index_path, settings.chunks_path)
    logger.info("ingest complete | documents=%d chunks=%d", len(documents), len(chunks))

    return {
        "document_count": len(documents),
        "chunk_count": len(chunks),
        "retriever_type": settings.retriever_type,
        "persisted_path": settings.index_path,
    }
