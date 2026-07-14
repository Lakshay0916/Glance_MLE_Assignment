"""Part B entrypoint: parse query -> embed -> Chroma top-N -> hybrid rerank -> top-k.

Usage:
    python retriever/search.py --query "A red tie and a white shirt in a formal setting." --k 5
"""

import argparse
import json
import os
import sys

import chromadb
from dotenv import load_dotenv

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from indexer.embeddings import FashionCLIPEmbedder
from retriever.query_parser import parse_query
from retriever.rerank import (
    attribute_match_score,
    environment_match_score,
    final_score,
    formality_match_score,
)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHROMA_DIR = os.path.join(REPO_ROOT, "chroma_store")
COLLECTION_NAME = "fashion_images"
# Environment/formality rerank bonuses can only promote candidates that are
# already in this pool -- they can't pull in a candidate that embedding
# search dropped. At pool=50, two genuine "white shirt in an office" photos
# ranked #55 and #504 by whole-image embedding similarity alone (a one-word
# difference like "office" vs "casual" barely shifts the text embedding),
# so the environment bonus never got a chance to act and "office" vs
# "casual" queries returned near-identical results. 200 is cheap at this
# dataset size (~930 images) and was enough to recover the #55 case; it
# won't rescue a match ranked in the hundreds, which is an accepted
# tradeoff of the two-stage embedding-then-rerank design rather than a
# fully solved retrieval problem.
CANDIDATE_POOL_SIZE = 200


class Retriever:
    def __init__(self, chroma_dir=CHROMA_DIR, collection_name=COLLECTION_NAME):
        self.embedder = FashionCLIPEmbedder()
        client = chromadb.PersistentClient(path=chroma_dir)
        self.collection = client.get_collection(collection_name)

    def search(self, raw_query: str, k: int = 5) -> list[dict]:
        parsed = parse_query(raw_query)
        query_embedding = self.embedder.encode_text(raw_query)[0].tolist()

        pool = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=CANDIDATE_POOL_SIZE,
            include=["metadatas", "documents", "distances"],
        )

        fully_out_of_vocab = (
            not parsed["pairs"] and parsed["environment"] is None and parsed["formality"] is None
        )
        if fully_out_of_vocab:
            print(
                f"[fallback] Query '{raw_query}' matched no vocab terms -- "
                "ranking by embedding similarity alone."
            )

        scored = []
        ids = pool["ids"][0]
        metadatas = pool["metadatas"][0]
        documents = pool["documents"][0]
        distances = pool["distances"][0]

        for image_id, metadata, filepath, distance in zip(ids, metadatas, documents, distances):
            embedding_similarity = 1.0 - distance  # Chroma cosine space: distance = 1 - cosine_sim
            regions = json.loads(metadata["regions"])

            if fully_out_of_vocab:
                score = embedding_similarity
                breakdown = {"embedding_similarity": embedding_similarity}
            else:
                attr_score = attribute_match_score(parsed["pairs"], regions)
                env_score = environment_match_score(parsed["environment"], metadata["environment"])
                form_score = formality_match_score(parsed["formality"], metadata["formality"])
                score = final_score(embedding_similarity, attr_score, env_score, form_score)
                breakdown = {
                    "embedding_similarity": embedding_similarity,
                    "attribute_score": attr_score,
                    "environment_score": env_score,
                    "formality_score": form_score,
                }

            scored.append(
                {
                    "image_id": image_id,
                    "filepath": filepath,
                    "score": score,
                    "breakdown": breakdown,
                    "regions": regions,
                    "environment": metadata["environment"],
                    "formality": metadata["formality"],
                }
            )

        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:k]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", required=True)
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()

    load_dotenv()
    retriever = Retriever()
    results = retriever.search(args.query, k=args.k)

    print(f"\nTop {len(results)} results for: {args.query!r}\n")
    for rank, result in enumerate(results, start=1):
        print(f"{rank}. {result['image_id']} (score={result['score']:.4f})")
        print(f"   file: {result['filepath']}")
        print(f"   breakdown: {result['breakdown']}")
        print(f"   regions: {result['regions']}")
        print(f"   environment={result['environment']} formality={result['formality']}")


if __name__ == "__main__":
    main()
