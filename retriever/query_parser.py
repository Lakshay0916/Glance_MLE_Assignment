"""spaCy dependency-based attribute-slot extraction for retrieval queries.

Plain token-distance matching misbinds attributes: in "a person wearing a
white shirt with a red tie", "white" and "tie" are numerically closer
together than "white" and "shirt". Dependency parsing avoids this by
attaching each color adjective (amod) to its actual syntactic head noun,
regardless of how the sentence is worded.

Environment/formality keywords are extracted separately via plain substring
match against ENVIRONMENTS/FORMALITY -- they're single standalone words in
the eval queries, with no binding ambiguity to resolve..
"""

import spacy

from indexer.vocab import COLORS, ENVIRONMENTS, FORMALITY, GARMENTS

_NLP = spacy.load("en_core_web_sm")

# How many head-hops to walk from a color token looking for a garment noun,
# beyond the immediate head. Covers e.g. compound-noun chains; the eval
# queries only ever need the immediate amod head, but this adds a little
# slack for phrasing spaCy attaches slightly differently.
_MAX_HEAD_HOPS = 3


def _find_garment_head(color_token):
    node = color_token.head
    hops = 0
    seen = set()
    while hops <= _MAX_HEAD_HOPS:
        if id(node) in seen:
            break
        seen.add(id(node))
        if node.lemma_.lower() in GARMENTS:
            return node.lemma_.lower()
        if node.head is node:  # reached the ROOT
            break
        node = node.head
        hops += 1
    return None


def extract_color_garment_pairs(doc) -> list[dict]:
    pairs = []
    for token in doc:
        if token.lemma_.lower() not in COLORS:
            continue
        garment = _find_garment_head(token)
        if garment is not None:
            pairs.append({"color": token.lemma_.lower(), "garment": garment})
    return pairs


def extract_keyword(text: str, vocab: list[str]) -> str | None:
    lowered = text.lower()
    for term in vocab:
        if term in lowered:
            return term
    return None


def parse_query(raw_query: str) -> dict:
    doc = _NLP(raw_query)
    return {
        "pairs": extract_color_garment_pairs(doc),
        "environment": extract_keyword(raw_query, ENVIRONMENTS),
        "formality": extract_keyword(raw_query, FORMALITY),
        "raw_query": raw_query,
    }
