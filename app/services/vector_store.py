from __future__ import annotations

import json
from pathlib import Path

import faiss
import numpy as np


class VectorStore:
    """Thin FAISS wrapper that keeps chunk metadata alongside the index."""

    def __init__(self, index: faiss.Index, chunks: list[dict]) -> None:
        self.index = index
        self.chunks = chunks

    @classmethod
    def build(cls, embeddings: np.ndarray, chunks: list[dict]) -> "VectorStore":
        # Inner product on L2-normalized vectors == cosine similarity.
        index = faiss.IndexFlatIP(embeddings.shape[1])
        index.add(embeddings)
        return cls(index, chunks)

    def save(self, index_path: str, chunks_path: str) -> None:
        Path(index_path).parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, index_path)
        Path(chunks_path).write_text(json.dumps(self.chunks), encoding="utf-8")

    @classmethod
    def load(cls, index_path: str, chunks_path: str) -> "VectorStore":
        index = faiss.read_index(index_path)
        chunks = json.loads(Path(chunks_path).read_text(encoding="utf-8"))
        return cls(index, chunks)

    def search(self, query_vector: np.ndarray, top_k: int) -> list[tuple[dict, float]]:
        if not self.chunks:
            return []
        query = query_vector.reshape(1, -1).astype("float32")
        scores, indices = self.index.search(query, min(top_k, len(self.chunks)))
        results: list[tuple[dict, float]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            results.append((self.chunks[idx], float(score)))
        return results
