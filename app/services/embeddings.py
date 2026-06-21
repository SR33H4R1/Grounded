from __future__ import annotations

import numpy as np
from openai import OpenAI

from app.core.config import get_settings


def _client() -> OpenAI:
    settings = get_settings()
    # OpenAI-compatible: works with OpenAI, a local Ollama server (/v1), or any
    # compatible gateway — chosen via EKA_LLM_BASE_URL / EKA_OLLAMA_HOST.
    return OpenAI(
        api_key=settings.api_key,
        base_url=settings.resolved_base_url,
        timeout=settings.request_timeout,
    )


def _normalize(vectors: np.ndarray) -> np.ndarray:
    """L2-normalize so inner-product search == cosine similarity."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (vectors / norms).astype("float32")


def embed_texts(texts: list[str]) -> np.ndarray:
    settings = get_settings()
    response = _client().embeddings.create(model=settings.embedding_model, input=texts)
    vectors = np.array([item.embedding for item in response.data], dtype="float32")
    return _normalize(vectors)


def embed_query(text: str) -> np.ndarray:
    return embed_texts([text])[0]
