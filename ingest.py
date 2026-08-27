"""Build the vector index from the PDFs in data/pdfs/.

    python ingest.py                 # default chunk settings from config.py
    python ingest.py --size 600 --overlap 100
"""

import argparse

import config
from src.chunking import chunk_pages
from src.pdf_loader import load_pdfs
from src.store import add_chunks, get_collection


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=config.CHUNK_SIZE,
                    help="words per chunk")
    ap.add_argument("--overlap", type=int, default=config.CHUNK_OVERLAP,
                    help="words shared between neighbouring chunks")
    args = ap.parse_args()

    print(f"Reading PDFs from {config.PDF_DIR} ...")
    pages = load_pdfs(config.PDF_DIR)
    print(f"  {len(pages)} pages with extractable text")

    chunks = chunk_pages(pages, args.size, args.overlap)
    print(f"Chunked into {len(chunks)} pieces "
          f"(size={args.size}, overlap={args.overlap})")

    print("Embedding and indexing (first run downloads the model) ...")
    collection = get_collection(reset=True)
    add_chunks(collection, chunks)

    print(f"Done. {collection.count()} chunks indexed at {config.CHROMA_DIR}")
    print("Now run: streamlit run app.py")


if __name__ == "__main__":
    main()
