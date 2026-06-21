from __future__ import annotations


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split text into overlapping character windows.

    Whitespace is normalized first so chunk boundaries are stable and
    embeddings aren't polluted by raw markdown spacing.
    """
    text = " ".join(text.split())
    if not text:
        return []
    if chunk_size <= 0 or len(text) <= chunk_size:
        return [text]

    step = max(1, chunk_size - overlap)
    chunks = [text[i : i + chunk_size] for i in range(0, len(text), step)]
    return [chunk.strip() for chunk in chunks if chunk.strip()]
