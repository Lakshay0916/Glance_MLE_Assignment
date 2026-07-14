"""Per-region garment/color tagging plus whole-image scene tagging.

Garment type prefers the segmentation model's own class where it maps
cleanly onto GARMENTS (skirt/pants/dress); the coarse "upper-clothes" class
(and the "whole-image" fallback, when segmentation finds no garment at all)
is resolved via FashionCLIP zero-shot classification instead. Color is never
FashionCLIP -- always the classical CV pipeline in color_utils.py. Environment
and formality are whole-image, FashionCLIP zero-shot judgments.
"""

from PIL import Image

from indexer.color_utils import classify_color
from indexer.embeddings import FashionCLIPEmbedder
from indexer.segmentation import ClothesSegmenter
from indexer.vocab import ENVIRONMENTS, FORMALITY, GARMENTS

# Segmentation labels that map directly onto a GARMENTS vocab term without
# needing a FashionCLIP fallback classification.
DIRECT_GARMENT_MAP = {
    "skirt": "skirt",
    "pants": "pants",
    "dress": "dress",
}


def resolve_garment_type(region_label: str, crop: Image.Image, embedder: FashionCLIPEmbedder) -> str:
    if region_label in DIRECT_GARMENT_MAP:
        return DIRECT_GARMENT_MAP[region_label]
    ranked = embedder.zero_shot_classify(crop, GARMENTS)
    return ranked[0][0]


def tag_image(
    image: Image.Image,
    image_id: str,
    image_source: str,
    segmenter: ClothesSegmenter,
    embedder: FashionCLIPEmbedder,
) -> dict:
    if image.mode != "RGB":
        image = image.convert("RGB")

    regions = segmenter.segment(image)

    tagged_regions = []
    for region in regions:
        garment = resolve_garment_type(region["label"], region["crop_image"], embedder)
        color, color_confidence = classify_color(region["crop_image"], region.get("mask"))
        tagged_regions.append(
            {
                "garment": garment,
                "color": color,
                "color_confidence": round(color_confidence, 4),
            }
        )

    env_ranked = embedder.zero_shot_classify(image, ENVIRONMENTS)
    formality_ranked = embedder.zero_shot_classify(image, FORMALITY)
    raw_environment_prediction = env_ranked[0][0]
    formality = formality_ranked[0][0]

    return {
        "image_id": image_id,
        "regions": tagged_regions,
        "environment": raw_environment_prediction,
        "formality": formality,
        "raw_environment_prediction": raw_environment_prediction,
        "image_source": image_source,
    }
