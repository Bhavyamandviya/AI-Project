"""Central configuration. Change things here, not scattered through the code."""

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).parent

# Reads .env if present, so your API key lives in a file git ignores
# rather than being pasted into the code.
load_dotenv(ROOT / ".env")

# --- Where things live ---------------------------------------------------
PDF_DIR = ROOT / "data" / "pdfs"
CHROMA_DIR = ROOT / "data" / "chroma"
COLLECTION_NAME = "notes"

# --- Chunking ------------------------------------------------------------
# These two are the main knobs your evaluation sweeps over (see eval/evaluate.py).
CHUNK_SIZE = 400        # words per chunk
CHUNK_OVERLAP = 80      # words repeated between neighbouring chunks

# --- Embeddings ----------------------------------------------------------
# 80MB, CPU-only, downloads once then works offline forever.
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# --- Retrieval -----------------------------------------------------------
TOP_K = 5               # how many chunks to feed the model

# --- LLM backend ---------------------------------------------------------
# "gemini" -> free tier API key, nothing to install locally  (default)
# "ollama" -> fully offline local model, needs `ollama serve` running
LLM_BACKEND = os.getenv("LLM_BACKEND", "gemini")

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")

# Optional offline fallback. On 16GB RAM llama3.2:3b is snappy and
# qwen2.5:7b is noticeably smarter while still fitting comfortably.
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
