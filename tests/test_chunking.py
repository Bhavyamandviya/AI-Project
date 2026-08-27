"""Plain-assert tests -- run with `python tests/test_chunking.py` (no pytest needed)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.chunking import chunk_page, chunk_pages


def test_short_text_is_one_chunk():
    assert chunk_page("one two three", size=10, overlap=2) == ["one two three"]


def test_empty_text_gives_nothing():
    assert chunk_page("   ", size=10, overlap=2) == []


def test_windows_overlap_correctly():
    words = [str(i) for i in range(10)]
    chunks = chunk_page(" ".join(words), size=4, overlap=2)
    # step = 2, so windows start at 0, 2, 4, 6
    assert chunks[0] == "0 1 2 3"
    assert chunks[1] == "2 3 4 5"
    assert chunks[-1].endswith("9")


def test_every_word_survives():
    words = [str(i) for i in range(37)]
    chunks = chunk_page(" ".join(words), size=5, overlap=1)
    seen = set()
    for c in chunks:
        seen.update(c.split())
    assert seen == set(words), "chunking dropped words"


def test_overlap_must_be_smaller_than_size():
    try:
        chunk_page("a b c", size=3, overlap=3)
    except ValueError:
        return
    raise AssertionError("expected ValueError when overlap >= size")


def test_metadata_is_carried_through():
    pages = [("notes.pdf", 1, "a b c d e f"), ("notes.pdf", 2, "g h i")]
    chunks = chunk_pages(pages, size=3, overlap=1)
    assert all(c.source == "notes.pdf" for c in chunks)
    assert {c.page for c in chunks} == {1, 2}
    assert [c.index for c in chunks] == list(range(len(chunks)))


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"  ok  {t.__name__}")
    print(f"\n{len(tests)} passed")
