"""Turn PDF pages into overlapping word-windows.

Kept separate from ingest.py so the evaluation can re-chunk at different
sizes without touching the rest of the pipeline.
"""

from dataclasses import dataclass


@dataclass
class Chunk:
    text: str
    source: str      # filename the text came from
    page: int        # 1-indexed page number
    index: int       # position of this chunk within the whole corpus


def chunk_page(text: str, size: int, overlap: int):
    """Split one page into overlapping windows of `size` words."""
    if overlap >= size:
        raise ValueError("overlap must be smaller than size, else we loop forever")

    words = text.split()
    if not words:
        return []

    step = size - overlap
    windows = []
    for start in range(0, len(words), step):
        window = words[start:start + size]
        if not window:
            break
        windows.append(" ".join(window))
        if start + size >= len(words):
            break   # this window already reached the end
    return windows


def chunk_pages(pages, size, overlap):
    """pages: list of (source, page_number, text). Returns a list of Chunk."""
    chunks = []
    for source, page_no, text in pages:
        for window in chunk_page(text, size, overlap):
            chunks.append(Chunk(text=window, source=source, page=page_no,
                                index=len(chunks)))
    return chunks
