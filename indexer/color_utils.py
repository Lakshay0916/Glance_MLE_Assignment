"""Classical CV color detection: median RGB -> LAB -> nearest vocab color (CIE76).

Deliberately simple and dependency-light (no k-means, no learned color model) —
median-per-channel RGB on a skin-masked, already-segmented crop is enough
signal at this dataset size. See indexer/vocab.py for the COLORS list this
matches against.
"""

import numpy as np
from PIL import Image
from skimage.color import rgb2hsv, rgb2lab

from indexer.vocab import COLORS


_COLOR_REFERENCE_RGB = {
    "red": (200, 30, 45),
    "blue": (30, 110, 210),
    "yellow": (255, 215, 0),
    "white": (255, 255, 255),
    "black": (20, 20, 20),
    "green": (0, 128, 0),
    "pink": (255, 192, 203),
    "orange": (255, 130, 0),
    "brown": (139, 69, 19),
    "gray": (128, 128, 128),
    "navy": (20, 30, 75),
    "beige": (245, 245, 220),
}

_FABRIC_BLEND_FACTOR = 0.7  # 1.0 = pure hue, 0.0 = flat mid-gray


def _fabric_blend(rgb: tuple[int, int, int]) -> np.ndarray:
    pure = np.array(rgb, dtype=np.float64)
    return _FABRIC_BLEND_FACTOR * pure + (1 - _FABRIC_BLEND_FACTOR) * 128.0

# Broad HSV skin-tone range (H in [0,1] fraction of 360deg) used to exclude
# exposed skin (open collar, rolled sleeve, neck/hands at crop edges) from the
# garment color read.
_SKIN_H_RANGE = (0.0, 0.11)
_SKIN_S_RANGE = (0.15, 0.75)
_SKIN_V_RANGE = (0.35, 0.95)

# Confidence is a normalized inverse LAB distance; distances beyond this are
# treated as zero confidence. Chosen empirically -- CIE76 distances between
# clearly-different hues in this reference set run up to ~150.
_MAX_LAB_DISTANCE = 80.0


def _reference_lab():
    names = list(_COLOR_REFERENCE_RGB.keys())
    rgb = np.array([_fabric_blend(_COLOR_REFERENCE_RGB[n]) for n in names]) / 255.0
    lab = rgb2lab(rgb.reshape(1, -1, 3)).reshape(-1, 3)
    return names, lab


_REFERENCE_NAMES, _REFERENCE_LAB = _reference_lab()

assert set(_COLOR_REFERENCE_RGB.keys()) == set(COLORS), (
    "color_utils reference colors must exactly match indexer/vocab.py COLORS"
)


def _skin_mask(hsv: np.ndarray) -> np.ndarray:
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    return (
        (h >= _SKIN_H_RANGE[0])
        & (h <= _SKIN_H_RANGE[1])
        & (s >= _SKIN_S_RANGE[0])
        & (s <= _SKIN_S_RANGE[1])
        & (v >= _SKIN_V_RANGE[0])
        & (v <= _SKIN_V_RANGE[1])
    )


def classify_color(crop: Image.Image, mask: np.ndarray | None = None) -> tuple[str, float]:
    """Return (nearest vocab color name, confidence in [0, 1]) for a garment crop.

    `mask`, if given, is a boolean array the same size as `crop` marking which
    pixels actually belong to the garment class -- the crop itself is an
    axis-aligned bounding box and commonly also covers background or other
    garments/body parts within its rectangle (e.g. shoes under a pants crop),
    which would otherwise contaminate the median color read.
    """
    if crop.mode != "RGB":
        crop = crop.convert("RGB")

    rgb = np.asarray(crop, dtype=np.float64) / 255.0
    hsv = rgb2hsv(rgb)
    skin = _skin_mask(hsv)

    pixels = rgb.reshape(-1, 3)
    keep = ~skin.reshape(-1)
    if mask is not None:
        keep &= mask.reshape(-1)

    non_skin = pixels[keep]
    if non_skin.shape[0] == 0:
        # Garment mask fully overlapped with the skin filter (or was empty) --
        # fall back to the mask alone, then to the whole crop as a last resort.
        if mask is not None and mask.any():
            non_skin = pixels[mask.reshape(-1)]
        else:
            non_skin = pixels

    median_rgb = np.median(non_skin, axis=0)
    median_lab = rgb2lab(median_rgb.reshape(1, 1, 3)).reshape(3)

    distances = np.linalg.norm(_REFERENCE_LAB - median_lab, axis=1)
    best_idx = int(np.argmin(distances))
    best_distance = float(distances[best_idx])

    confidence = max(0.0, 1.0 - best_distance / _MAX_LAB_DISTANCE)
    return _REFERENCE_NAMES[best_idx], confidence


def get_dominant_color(crop: Image.Image, mask: np.ndarray | None = None) -> str:
    """Thin wrapper returning just the color name, for easy standalone unit testing."""
    color_name, _ = classify_color(crop, mask)
    return color_name
