"""Build the local image dataset: Fashionpedia subsample + Unsplash top-up.

Writes images to data/images/ and a manifest to data/manifest.csv with columns
image_id, filepath, source. Run once, before indexing.
"""

import csv
import os
import time

import requests
from dotenv import load_dotenv

load_dotenv()

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMAGES_DIR = os.path.join(REPO_ROOT, "data", "images")
MANIFEST_PATH = os.path.join(REPO_ROOT, "data", "manifest.csv")

FASHIONPEDIA_SAMPLE_SIZE = 750
UNSPLASH_QUERIES = [
    "office business attire",
    "person yellow raincoat",
    "park bench blue shirt",
    "casual city walk outfit",
]
UNSPLASH_PER_QUERY = 45  # ~4 queries x 45 = ~180 images, within the 150-200 target
UNSPLASH_PER_PAGE = 30
UNSPLASH_ACCESS_KEY = os.environ.get("UNSPLASH_ACCESS_KEY")


def download_fashionpedia(manifest_rows):
    from datasets import load_dataset

    print("Loading Fashionpedia (train split)...")
    ds = load_dataset("detection-datasets/fashionpedia", split="train")

    category_names = ds.features["objects"]["category"].feature.names
    print(f"Fashionpedia category names ({len(category_names)}):")
    print(category_names)

    ds = ds.shuffle(seed=42).select(range(FASHIONPEDIA_SAMPLE_SIZE))

    print(f"Saving {len(ds)} Fashionpedia images to {IMAGES_DIR} ...")
    for row in ds:
        image_id = f"fashionpedia_{row['image_id']}"
        filename = f"{image_id}.jpg"
        filepath = os.path.join(IMAGES_DIR, filename)
        img = row["image"]
        if img.mode != "RGB":
            img = img.convert("RGB")
        img.save(filepath, "JPEG")
        manifest_rows.append(
            {"image_id": image_id, "filepath": filepath, "source": "fashionpedia"}
        )

    print(f"Fashionpedia: saved {len(ds)} images.")


def download_unsplash(manifest_rows):
    if not UNSPLASH_ACCESS_KEY:
        print("UNSPLASH_ACCESS_KEY not set, skipping Unsplash top-up.")
        return

    seen_ids = set()
    total_saved = 0

    for query in UNSPLASH_QUERIES:
        collected = 0
        page = 1
        target = UNSPLASH_PER_QUERY
        print(f"Searching Unsplash for '{query}' (target {target} images)...")

        while collected < target:
            resp = requests.get(
                "https://api.unsplash.com/search/photos",
                headers={"Authorization": f"Client-ID {UNSPLASH_ACCESS_KEY}"},
                params={"query": query, "per_page": UNSPLASH_PER_PAGE, "page": page},
            )
            time.sleep(0.3)
            if resp.status_code != 200:
                print(f"  Unsplash search failed ({resp.status_code}): {resp.text[:200]}")
                break

            results = resp.json().get("results", [])
            if not results:
                break

            for result in results:
                if collected >= target:
                    break
                photo_id = result["id"]
                if photo_id in seen_ids:
                    continue
                seen_ids.add(photo_id)

                image_url = result["urls"]["regular"]
                img_resp = requests.get(image_url)
                time.sleep(0.3)
                if img_resp.status_code != 200:
                    continue

                image_id = f"unsplash_{photo_id}"
                filename = f"{image_id}.jpg"
                filepath = os.path.join(IMAGES_DIR, filename)
                with open(filepath, "wb") as f:
                    f.write(img_resp.content)

                manifest_rows.append(
                    {"image_id": image_id, "filepath": filepath, "source": "unsplash"}
                )
                collected += 1
                total_saved += 1

            page += 1

        print(f"  Saved {collected} images for '{query}'.")

    print(f"Unsplash: saved {total_saved} images total.")


def main():
    os.makedirs(IMAGES_DIR, exist_ok=True)
    manifest_rows = []

    download_fashionpedia(manifest_rows)
    download_unsplash(manifest_rows)

    with open(MANIFEST_PATH, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["image_id", "filepath", "source"])
        writer.writeheader()
        writer.writerows(manifest_rows)

    print(f"Manifest written to {MANIFEST_PATH} ({len(manifest_rows)} rows total).")


if __name__ == "__main__":
    main()
