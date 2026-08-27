"""Ask a question from the terminal, without starting the web UI.

    python ask.py "what is gradient descent"
"""

import sys

from src.qa import answer
from src.store import get_collection


def main():
    if len(sys.argv) < 2:
        print('Usage: python ask.py "your question"')
        raise SystemExit(1)

    question = " ".join(sys.argv[1:])
    collection = get_collection()

    text, hits = answer(collection, question)
    print("\n" + text + "\n")

    if hits:
        print("Sources:")
        for i, h in enumerate(hits, start=1):
            print(f"  [{i}] {h['source']}, page {h['page']} "
                  f"(distance {h['distance']:.3f})")


if __name__ == "__main__":
    main()
