"""Ask a question from the terminal, without starting the web UI.

    python ask.py "what is gradient descent"
    python ask.py --retrieval-only "what is gradient descent"

--retrieval-only skips the LLM entirely and just shows which chunks were
retrieved. Useful for debugging retrieval quality without spending API quota,
and it works with no API key at all.
"""

import argparse

from src.qa import answer
from src.store import get_collection, search


def print_sources(hits):
    print("Sources:")
    for i, h in enumerate(hits, start=1):
        print(f"  [{i}] {h['source']}, page {h['page']} "
              f"(distance {h['distance']:.3f})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="+")
    ap.add_argument("--retrieval-only", action="store_true",
                    help="show retrieved chunks without calling the LLM")
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--show-text", action="store_true",
                    help="also print the text of each retrieved chunk")
    args = ap.parse_args()

    question = " ".join(args.question)
    collection = get_collection()

    if args.retrieval_only:
        hits = search(collection, question, top_k=args.top_k)
        print(f"\nQ: {question}\n")
        print_sources(hits)
        if args.show_text:
            for i, h in enumerate(hits, start=1):
                print(f"\n--- [{i}] {h['source']} p{h['page']} ---")
                print(h["text"][:400] + ("..." if len(h["text"]) > 400 else ""))
        return

    text, hits = answer(collection, question, top_k=args.top_k)
    print("\n" + text + "\n")
    if hits:
        print_sources(hits)


if __name__ == "__main__":
    main()
