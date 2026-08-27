"""Retrieval-augmented answering: retrieve chunks, then make the model cite them."""

from src import llm
from src.store import search

PROMPT = """You are helping a student revise from their own lecture notes.

Answer the question using ONLY the numbered sources below. After every claim,
cite the source you took it from like [1] or [2, 3]. If the sources do not
contain the answer, say exactly: "That isn't covered in these notes." Do not
use outside knowledge.

SOURCES
{sources}

QUESTION
{question}

ANSWER"""


def format_sources(hits):
    return "\n\n".join(
        f"[{i}] ({h['source']}, page {h['page']})\n{h['text']}"
        for i, h in enumerate(hits, start=1)
    )


def answer(collection, question, top_k=None):
    """Returns (answer_text, hits) so the UI can show the citations alongside."""
    hits = search(collection, question, top_k=top_k)
    if not hits:
        return "Nothing has been indexed yet -- run `python ingest.py` first.", []

    prompt = PROMPT.format(sources=format_sources(hits), question=question)
    return llm.ask(prompt), hits
