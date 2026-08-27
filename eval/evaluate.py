"""Measure how good the RETRIEVAL is, and sweep chunk size to find the best setting.

This is the part that turns the project into a project: it produces numbers and
a plot you can put in your report, instead of just a working demo.

Metrics
  recall@k  -- fraction of questions where the correct page appears in the top k
  MRR       -- mean reciprocal rank; 1.0 if the right page is always first,
               0.5 if it's typically second, and so on. Rewards ranking, not
               just presence.

Usage
  1. Copy eval/questions.example.json to eval/questions.json and write 30-50
     real questions from your own notes, each tagged with the source PDF and
     the page that actually answers it.
  2. python eval/evaluate.py
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config
from src.chunking import chunk_pages
from src.pdf_loader import load_pdfs
from src.store import add_chunks, get_collection, search

QUESTIONS = Path(__file__).parent / "questions.json"
RESULTS = Path(__file__).parent / "results"


def load_questions():
    if not QUESTIONS.exists():
        raise SystemExit(
            f"{QUESTIONS} not found. Copy questions.example.json to "
            "questions.json and fill it with questions from your own notes."
        )
    return json.loads(QUESTIONS.read_text())


def evaluate(pages, questions, size, overlap, top_k):
    """Index at this chunk setting, then score every question. Returns (recall, mrr)."""
    chunks = chunk_pages(pages, size, overlap)

    # Ephemeral collection: the sweep never touches your real index.
    collection = get_collection(name=f"eval-{size}-{overlap}", reset=True,
                                persist=False)
    add_chunks(collection, chunks)

    hit_count = 0
    reciprocal_ranks = []

    for q in questions:
        hits = search(collection, q["question"], top_k=top_k)

        rank = None
        for i, h in enumerate(hits, start=1):
            if h["source"] == q["source"] and h["page"] == q["page"]:
                rank = i
                break

        if rank:
            hit_count += 1
            reciprocal_ranks.append(1 / rank)
        else:
            reciprocal_ranks.append(0.0)

    recall = hit_count / len(questions)
    mrr = sum(reciprocal_ranks) / len(questions)
    return recall, mrr, len(chunks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[200, 400, 800],
                    help="chunk sizes (in words) to compare")
    ap.add_argument("--overlap-ratio", type=float, default=0.2,
                    help="overlap as a fraction of chunk size")
    ap.add_argument("--top-k", type=int, default=config.TOP_K)
    args = ap.parse_args()

    questions = load_questions()
    pages = load_pdfs(config.PDF_DIR)
    print(f"{len(questions)} questions, {len(pages)} pages, top_k={args.top_k}\n")

    rows = []
    for size in args.sizes:
        overlap = int(size * args.overlap_ratio)
        recall, mrr, n_chunks = evaluate(pages, questions, size, overlap, args.top_k)
        rows.append((size, overlap, n_chunks, recall, mrr))
        print(f"size={size:<5} overlap={overlap:<4} chunks={n_chunks:<6} "
              f"recall@{args.top_k}={recall:.3f}  MRR={mrr:.3f}")

    best = max(rows, key=lambda r: r[4])
    print(f"\nBest by MRR: chunk size {best[0]} (overlap {best[1]}) "
          f"-> recall {best[3]:.3f}, MRR {best[4]:.3f}")
    print("Put that number in config.CHUNK_SIZE and re-run ingest.py.")

    save_outputs(rows, args.top_k)


def save_outputs(rows, top_k):
    RESULTS.mkdir(exist_ok=True)

    csv_path = RESULTS / "chunk_sweep.csv"
    with csv_path.open("w") as f:
        f.write(f"chunk_size,overlap,n_chunks,recall_at_{top_k},mrr\n")
        for size, overlap, n_chunks, recall, mrr in rows:
            f.write(f"{size},{overlap},{n_chunks},{recall:.4f},{mrr:.4f}\n")

    try:
        import matplotlib
        matplotlib.use("Agg")   # no display needed
        import matplotlib.pyplot as plt
    except ImportError:
        print(f"\nSaved {csv_path} (install matplotlib for the plot)")
        return

    sizes = [r[0] for r in rows]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(sizes, [r[3] for r in rows], marker="o", label=f"recall@{top_k}")
    ax.plot(sizes, [r[4] for r in rows], marker="s", label="MRR")
    ax.set_xlabel("chunk size (words)")
    ax.set_ylabel("score")
    ax.set_ylim(0, 1.05)
    ax.set_title("Retrieval quality vs chunk size")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()

    plot_path = RESULTS / "chunk_sweep.png"
    fig.savefig(plot_path, dpi=150)
    print(f"\nSaved {csv_path} and {plot_path}")


if __name__ == "__main__":
    main()
