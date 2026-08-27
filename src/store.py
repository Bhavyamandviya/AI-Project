"""Embedding + vector store. We call sentence-transformers ourselves rather than
letting Chroma do it, so the embedding step is explicit and easy to swap out.
"""

import chromadb
from sentence_transformers import SentenceTransformer

import config

_model = None


def get_embedder():
    """Loaded lazily and cached -- the first call downloads ~80MB, then it's offline."""
    global _model
    if _model is None:
        _model = SentenceTransformer(config.EMBED_MODEL)
    return _model


def embed(texts):
    return get_embedder().encode(list(texts), show_progress_bar=False).tolist()


def get_collection(name=None, reset=False, persist=True):
    """Open (or recreate) a Chroma collection.

    persist=False gives an in-memory collection, which is what the evaluation
    uses so its chunk-size sweep never clobbers your real index.
    """
    name = name or config.COLLECTION_NAME
    client = (chromadb.PersistentClient(path=str(config.CHROMA_DIR))
              if persist else chromadb.EphemeralClient())

    if reset:
        try:
            client.delete_collection(name)
        except Exception:
            pass  # didn't exist yet -- nothing to reset

    # Cosine similarity suits normalised sentence embeddings better than the
    # default squared-L2.
    return client.get_or_create_collection(name=name,
                                           metadata={"hnsw:space": "cosine"})


def add_chunks(collection, chunks, batch_size=128):
    """Embed and insert Chunk objects in batches so memory stays flat."""
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start:start + batch_size]
        collection.add(
            ids=[f"chunk-{c.index}" for c in batch],
            documents=[c.text for c in batch],
            embeddings=embed([c.text for c in batch]),
            metadatas=[{"source": c.source, "page": c.page} for c in batch],
        )


def search(collection, question, top_k=None):
    """Returns the top-k chunks as dicts: text, source, page, distance."""
    top_k = top_k or config.TOP_K
    res = collection.query(query_embeddings=embed([question]), n_results=top_k)

    hits = []
    for text, meta, dist in zip(res["documents"][0],
                                res["metadatas"][0],
                                res["distances"][0]):
        hits.append({"text": text, "source": meta["source"],
                     "page": meta["page"], "distance": dist})
    return hits
