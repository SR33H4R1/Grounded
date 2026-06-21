from app.services.chunking import chunk_text


def test_empty_text_returns_no_chunks():
    assert chunk_text("", 100, 10) == []


def test_short_text_is_one_chunk():
    assert chunk_text("hello world", 100, 10) == ["hello world"]


def test_whitespace_is_normalized():
    assert chunk_text("hello   \n\n  world", 100, 0) == ["hello world"]


def test_long_text_splits_into_bounded_overlapping_chunks():
    text = "word " * 400  # ~2000 chars after normalization
    chunks = chunk_text(text, 200, 40)
    assert len(chunks) > 1
    assert all(len(chunk) <= 200 for chunk in chunks)
