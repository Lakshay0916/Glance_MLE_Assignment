"""Part A entrypoint: segment -> tag -> embed -> store every image in data/images/
into a local Chroma collection.

Usage:
    python indexer/build_index.py
    python indexer/build_index.py --limit 20        # small-batch smoke test
"""

import argparse
import csv
import json
import os
import sys
import time

import chromadb
from dotenv import load_dotenv
from PIL import Image, ImageFile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from indexer.embeddings import FashionCLIPEmbedder
from indexer.segmentation import ClothesSegmenter
from indexer.tagging import tag_image

ImageFile.LOAD_TRUNCATED_IMAGES = True

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MANIFEST_PATH = os.path.join(REPO_ROOT, "data", "manifest.csv")
CHROMA_DIR = os.path.join(REPO_ROOT, "chroma_store")
COLLECTION_NAME = "fashion_images"
BATCH_SIZE = 12


def load_manifest(manifest_path, limit=None):
    rows = []
    with open(manifest_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)
    if limit is not None:
        rows = rows[:limit]
    return rows


def tag_result_to_metadata(tag_result: dict) -> dict:
    """Flatten the tag_image() result into Chroma-compatible (flat, scalar) metadata."""
    return {
        "regions": json.dumps(tag_result["regions"]),
        "environment": tag_result["environment"],
        "formality": tag_result["formality"],
        "raw_environment_prediction": tag_result["raw_environment_prediction"],
        "image_source": tag_result["image_source"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="Only index the first N manifest rows")
    parser.add_argument("--manifest", default=MANIFEST_PATH)
    parser.add_argument("--chroma-dir", default=CHROMA_DIR)
    parser.add_argument("--collection-name", default=COLLECTION_NAME)
    args = parser.parse_args()

    load_dotenv()

    rows = load_manifest(args.manifest, args.limit)
    print(f"Indexing {len(rows)} images from {args.manifest}")

    segmenter = ClothesSegmenter()
    embedder = FashionCLIPEmbedder()
    print(f"Segmenter device: {segmenter.device}, Embedder device: {embedder.device}")

    client = chromadb.PersistentClient(path=args.chroma_dir)
    collection = client.get_or_create_collection(
        name=args.collection_name, metadata={"hnsw:space": "cosine"}
    )

    start = time.time()
    processed = 0
    failed = 0

    for batch_start in range(0, len(rows), BATCH_SIZE):
        batch = rows[batch_start : batch_start + BATCH_SIZE]

        ids, embeddings, metadatas, documents = [], [], [], []
        for row in batch:
            image_id, filepath, source = row["image_id"], row["filepath"], row["source"]
            try:
                image = Image.open(filepath)
                tag_result = tag_image(
                    image, image_id=image_id, image_source=source, segmenter=segmenter, embedder=embedder
                )
                embedding = embedder.encode_image(image)[0]
            except Exception as e:
                print(f"  [skip] {image_id}: {e}")
                failed += 1
                continue

            ids.append(image_id)
            embeddings.append(embedding.tolist())
            metadatas.append(tag_result_to_metadata(tag_result))
            documents.append(filepath)

        if ids:
            collection.upsert(ids=ids, embeddings=embeddings, metadatas=metadatas, documents=documents)

        processed += len(batch)
        elapsed = time.time() - start
        rate = processed / elapsed if elapsed > 0 else 0
        print(f"  {processed}/{len(rows)} processed ({rate:.2f} img/s, {failed} failed)")

    print(f"Done. Collection '{args.collection_name}' now has {collection.count()} items.")


if __name__ == "__main__":
    main()
