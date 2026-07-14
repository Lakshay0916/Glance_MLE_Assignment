"""Fixed vocabularies shared by the indexer (tagging) and the retriever (query parsing).

Imported from this single file on both sides so tags and query terms are always
drawn from the same list.
"""

COLORS = [
    "red",
    "blue",
    "yellow",
    "white",
    "black",
    "green",
    "pink",
    "orange",
    "brown",
    "gray",
    "navy",
    "beige",
]

GARMENTS = [
    "shirt",
    "blazer",
    "hoodie",
    "t-shirt",
    "dress",
    "jacket",
    "coat",
    "raincoat",
    "tie",
    "pants",
    "skirt",
    "sweater",
]

ENVIRONMENTS = [
    "office",
    "street",
    "park",
    "home",
    "urban outdoor",
    "indoor",
]

FORMALITY = [
    "formal",
    "casual",
    "outerwear",
]
