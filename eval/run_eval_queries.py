"""Run the 5 assignment evaluation queries and print top-5 results for manual review.

No automated metric is computed -- no ground-truth labels exist for this
dataset. This script is for qualitative inspection only.
"""

import os
import sys

from dotenv import load_dotenv

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from retriever.search import Retriever

EVAL_QUERIES = [
    "A person in a bright yellow raincoat.",
    "Professional business attire inside a modern office.",
    "Someone wearing a blue shirt sitting on a park bench.",
    "Casual weekend outfit for a city walk.",
    "A red tie and a white shirt in a formal setting.",
]


def main():
    load_dotenv()
    retriever = Retriever()

    for query in EVAL_QUERIES:
        print("=" * 100)
        print(f"QUERY: {query}")
        print("=" * 100)
        results = retriever.search(query, k=5)
        for rank, result in enumerate(results, start=1):
            print(f"\n{rank}. {result['image_id']}  score={result['score']:.4f}")
            print(f"   file: {result['filepath']}")
            print(f"   breakdown: {result['breakdown']}")
            print(f"   regions: {result['regions']}")
            print(f"   environment={result['environment']} formality={result['formality']}")
        print()


if __name__ == "__main__":
    main()
