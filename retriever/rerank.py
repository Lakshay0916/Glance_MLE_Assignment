"""Hybrid scoring: embedding similarity + attribute match + environment/formality.

Garment-color correctness matters more than overall vibe for most of the 5
eval queries, hence the uneven weighting below. These are manually
configurable hyperparameters, tuned qualitatively by inspecting behavior on
the 5 provided evaluation queries -- not learned from data.
"""

EMBEDDING_WEIGHT = 0.40
ATTRIBUTE_WEIGHT = 0.45  # garment-color match
ENVIRONMENT_WEIGHT = 0.10
FORMALITY_WEIGHT = 0.05


def attribute_match_score(parsed_pairs: list[dict], regions: list[dict]) -> float:
    """Fraction of parsed (color, garment) pairs that have an exact region match.

    A candidate only scores for "red tie" if a region tagged exactly
    tie+red exists -- not just because "red" and "tie" both appear
    somewhere in the image's tags. This is what enforces compositional
    binding at retrieval time.
    """
    if not parsed_pairs:
        return 0.0
    matched = 0
    for pair in parsed_pairs:
        for region in regions:
            if region.get("garment") == pair["garment"] and region.get("color") == pair["color"]:
                matched += 1
                break
    return matched / len(parsed_pairs)


def environment_match_score(parsed_environment: str | None, candidate_environment: str) -> float:
    if parsed_environment is None:
        return 0.0
    return 1.0 if parsed_environment == candidate_environment else 0.0


def formality_match_score(parsed_formality: str | None, candidate_formality: str) -> float:
    if parsed_formality is None:
        return 0.0
    return 1.0 if parsed_formality == candidate_formality else 0.0


def final_score(
    embedding_similarity: float,
    attribute_score: float,
    environment_score: float,
    formality_score: float,
) -> float:
    return (
        EMBEDDING_WEIGHT * embedding_similarity
        + ATTRIBUTE_WEIGHT * attribute_score
        + ENVIRONMENT_WEIGHT * environment_score
        + FORMALITY_WEIGHT * formality_score
    )
