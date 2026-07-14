# Fashion Retrieval

A two-part system for a Glance ML internship assignment: an **Indexer** that
processes a fashion image dataset into a searchable vector store, and a
**Retriever** that takes natural language queries and returns the top-k
matching images.

## Why per-region tagging + hybrid rerank

Vanilla CLIP pools an entire image (or sentence) into a single embedding, so
it has no notion of which attribute binds to which garment -- it cannot
reliably distinguish "red shirt, blue pants" from "blue shirt, red pants."
This system sidesteps that limitation without any training or fine-tuning:
at index time, each image is segmented into garment regions
(`mattmdjaga/segformer_b2_clothes`), and each region gets its own garment
type and color tag, stored as structured metadata alongside a whole-image
FashionCLIP embedding. At query time, a query like "a red tie and a white
shirt" is parsed with spaCy dependency parsing into explicit `(color,
garment)` pairs -- not just a bag of color/garment words -- and a candidate
image only scores for "red tie" if it has a region tagged exactly `tie` +
`red`, not merely because both words appear somewhere in its tags. The final
ranking blends this attribute-match score with whole-image embedding
similarity (for style/vibe queries that don't reduce to discrete tags) plus
smaller environment/formality bonuses, so compositional binding is enforced
where the vocabulary supports it while embedding similarity still carries
queries that don't have a strong color/garment anchor.

**Known limitation:** the segmentation model performs semantic (not
instance) segmentation with a coarse label set (`Upper-clothes`, `Skirt`,
`Pants`, `Dress`) -- it has no separate "tie" class, so a tie worn over a
shirt shares one mask with the shirt/jacket beneath it. For images where a
tie can't be visually isolated from the garment underneath, compositional
matching on `(tie, <color>)` falls back to whole-image embedding similarity.
Instance segmentation or a dedicated accessory detector would resolve this
but was out of scope for this build.

## Setup

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

Create a `.env` file (already gitignored) with:

```
HF_TOKEN=your_huggingface_token
UNSPLASH_ACCESS_KEY=your_unsplash_access_key
```

Model downloads (FashionCLIP, segformer_b2_clothes) happen automatically on
first run via `huggingface_hub`, picking up `HF_TOKEN` from the environment.

## Running the pipeline

**1. Download the dataset** (Fashionpedia subsample + Unsplash top-up, ~930
images total, saved to `data/images/` with `data/manifest.csv`):

```bash
python scripts/download_dataset.py
```

**2. Build the index** (segmentation + color detection + FashionCLIP
tagging + embedding, stored in a local Chroma collection at
`./chroma_store/`):

```bash
python indexer/build_index.py
# or, for a quick smoke test on a subset:
python indexer/build_index.py --limit 20
```

Indexing ~900-1000 images takes roughly 15-40 minutes on Apple Silicon MPS
(faster if your machine's unified memory and thermal headroom allow larger
sustained batches); this is normal.

**3. Run a single query:**

```bash
python retriever/search.py --query "A red tie and a white shirt in a formal setting." --k 5
```

**4. Run the 5 assignment evaluation queries:**

```bash
python eval/run_eval_queries.py
```

This prints top-5 results (image id, filepath, score breakdown, per-region
tags) for each of the 5 queries, for manual/qualitative review -- no
automated metric is computed, since no ground-truth labels exist for this
dataset.

## Repo structure

```
fashion-retrieval/
├── data/
│   ├── images/                  # downloaded/sourced images
│   └── manifest.csv             # image_id, filepath, source
├── indexer/                     # Part A -- offline, writes to chroma_store/
│   ├── build_index.py           # main entrypoint
│   ├── segmentation.py          # clothes segmentation (segformer_b2_clothes)
│   ├── embeddings.py            # FashionCLIP embedding + zero-shot wrapper
│   ├── color_utils.py           # classical CV color detection (median RGB -> LAB -> nearest)
│   ├── tagging.py               # per-region garment/color + whole-image scene tags
│   └── vocab.py                 # shared fixed vocabularies
├── retriever/                   # Part B -- reads from chroma_store/
│   ├── search.py                # main entrypoint
│   ├── query_parser.py          # spaCy dependency-based attribute-slot extraction
│   └── rerank.py                # hybrid scoring (embedding + attribute + env + formality)
├── scripts/
│   └── download_dataset.py
├── eval/
│   └── run_eval_queries.py
└── chroma_store/                # local persistent Chroma DB (generated)
```

The indexer and retriever share no runtime state -- only `indexer/vocab.py`
and the on-disk Chroma collection connect them.

## Hyperparameters

Retrieval reranking weights (`retriever/rerank.py`) are manually configured,
tuned qualitatively against the 5 eval queries rather than learned:

```python
EMBEDDING_WEIGHT = 0.40
ATTRIBUTE_WEIGHT = 0.45   # garment-color match
ENVIRONMENT_WEIGHT = 0.10
FORMALITY_WEIGHT = 0.05
```

If a query produces no parsed `(color, garment)` pairs and no
environment/formality keyword hits (fully out-of-vocabulary), attribute
scoring is skipped entirely and results are ranked by embedding similarity
alone -- this fallback is logged, not silently applied.

**Candidate pool size** (`CANDIDATE_POOL_SIZE` in `retriever/search.py`,
currently 200): the environment/formality/attribute rerank can only promote
candidates that survive the initial Chroma nearest-neighbor pass -- it can't
pull in a match that whole-image embedding search dropped. With a pool of
50, two genuine "white shirt in an office" photos ranked #55 and #504 by
embedding similarity alone (changing one word like "office" to "casual"
barely shifts the text embedding), so the environment bonus never got a
chance to act and both queries returned near-identical results. 200 is cheap
at this dataset size (~930 images) and recovers the #55 case; it won't
rescue a true match ranked in the hundreds, which is an accepted tradeoff of
the two-stage embedding-then-rerank design.

## Future work (out of scope for this build)

- Instance segmentation or a dedicated accessory detector, to separate ties
  and similar layered items from the garment beneath them.
- K-means clustering for multi-color garments (patterns, prints) instead of
  a single dominant color per region.
- CIE94/CIEDE2000 distance instead of CIE76 for perceptually finer color
  matching.
- Extending `raw_environment_prediction` toward real location/weather
  inference.
