import numpy as np

from app.services.vector_store import VectorStore


def _unit(vector: list[float]) -> np.ndarray:
    arr = np.array(vector, dtype="float32")
    return arr / np.linalg.norm(arr)


def _make_store() -> VectorStore:
    vectors = np.array([_unit([1, 0]), _unit([0, 1]), _unit([0.9, 0.1])], dtype="float32")
    chunks = [
        {"text": "alpha", "source": "a.md", "minimum_role": "public"},
        {"text": "beta", "source": "b.md", "minimum_role": "public"},
        {"text": "gamma", "source": "c.md", "minimum_role": "internal"},
    ]
    return VectorStore.build(vectors, chunks)


def test_search_returns_nearest_first():
    store = _make_store()
    results = store.search(_unit([1, 0]), top_k=2)
    assert results[0][0]["source"] == "a.md"
    assert len(results) == 2


def test_save_and_load_roundtrip(tmp_path):
    store = _make_store()
    index_path = str(tmp_path / "index.faiss")
    chunks_path = str(tmp_path / "chunks.json")
    store.save(index_path, chunks_path)

    loaded = VectorStore.load(index_path, chunks_path)
    assert len(loaded.chunks) == 3
    assert loaded.search(_unit([0, 1]), top_k=1)[0][0]["source"] == "b.md"
