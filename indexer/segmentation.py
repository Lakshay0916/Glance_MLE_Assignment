"""Clothes segmentation wrapper around mattmdjaga/segformer_b2_clothes.

Produces one crop per garment-bearing semantic class present in the image
(Upper-clothes, Skirt, Pants, Dress). Accessory/body classes (hat, hair, shoes,
face, limbs, bag, belt, scarf, sunglasses, background) are not garments in our
vocab and are dropped. If no garment class is found, the whole image is
returned as a single fallback region so the pipeline never crashes on a hard
image.
"""

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForSemanticSegmentation, SegformerImageProcessor

MODEL_NAME = "mattmdjaga/segformer_b2_clothes"

# Segformer id2label classes we treat as garment regions worth tagging.
# "Upper-clothes" is intentionally coarse (shirt/jacket/sweater/coat/tie all
# fall under it, since this is semantic not instance segmentation) and gets
# resolved to a specific GARMENTS term later via FashionCLIP zero-shot.
GARMENT_LABELS = {
    "Upper-clothes": "upper-clothes",
    "Skirt": "skirt",
    "Pants": "pants",
    "Dress": "dress",
}

PAD_FRACTION = 0.10

# Segmentation occasionally throws a handful of stray misclassified pixels for
# a class that isn't actually present (e.g. 1-2px "pants" noise on a dress
# photo). Drop any region whose raw mask bbox is smaller than this on either
# side before padding — real garment regions are far larger than this.
MIN_REGION_SIDE_PX = 15


class ClothesSegmenter:
    def __init__(self, device=None):
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self.processor = SegformerImageProcessor.from_pretrained(MODEL_NAME)
        self.model = AutoModelForSemanticSegmentation.from_pretrained(MODEL_NAME)
        self.model.to(self.device)
        self.model.eval()
        self.id2label = self.model.config.id2label

    def _predict_mask(self, image: Image.Image) -> np.ndarray:
        inputs = self.processor(images=image, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        try:
            with torch.no_grad():
                outputs = self.model(**inputs)
        except NotImplementedError:
            # Fallback for any MPS-unsupported op during segmentation inference.
            self.model.to("cpu")
            inputs = {k: v.to("cpu") for k, v in inputs.items()}
            with torch.no_grad():
                outputs = self.model(**inputs)
            self.model.to(self.device)

        logits = outputs.logits.cpu()
        upsampled = torch.nn.functional.interpolate(
            logits, size=image.size[::-1], mode="bilinear", align_corners=False
        )
        pred_mask = upsampled.argmax(dim=1)[0].numpy()
        return pred_mask

    @staticmethod
    def _bbox_from_mask(mask: np.ndarray, class_id: int, pad_fraction: float):
        ys, xs = np.where(mask == class_id)
        if len(xs) == 0:
            return None
        x_min, x_max = xs.min(), xs.max()
        y_min, y_max = ys.min(), ys.max()
        w, h = x_max - x_min, y_max - y_min
        if w < MIN_REGION_SIDE_PX or h < MIN_REGION_SIDE_PX:
            return None
        pad_x, pad_y = int(w * pad_fraction), int(h * pad_fraction)
        return (
            max(0, x_min - pad_x),
            max(0, y_min - pad_y),
            x_max + pad_x,
            y_max + pad_y,
        )

    def segment(self, image: Image.Image):
        """Return a list of {region_id, label, crop_image} dicts for one image."""
        if image.mode != "RGB":
            image = image.convert("RGB")

        mask = self._predict_mask(image)
        img_w, img_h = image.size

        regions = []
        region_id = 0
        for class_id, class_name in self.id2label.items():
            class_id = int(class_id)
            if class_name not in GARMENT_LABELS:
                continue
            bbox = self._bbox_from_mask(mask, class_id, PAD_FRACTION)
            if bbox is None:
                continue
            x_min, y_min, x_max, y_max = bbox
            x_max, y_max = min(img_w, x_max), min(img_h, y_max)
            if x_max <= x_min or y_max <= y_min:
                continue
            crop = image.crop((x_min, y_min, x_max, y_max))
            # Pixel-level mask within the crop, restricted to this class. The
            # bbox itself is axis-aligned so it typically also covers slivers
            # of background/other garments (e.g. shoes at the bottom of a
            # "Pants" bbox) -- passing this mask lets color_utils read only
            # the true garment pixels instead of the whole rectangle.
            region_mask = mask[y_min:y_max, x_min:x_max] == class_id
            regions.append(
                {
                    "region_id": region_id,
                    "label": GARMENT_LABELS[class_name],
                    "crop_image": crop,
                    "bbox": (int(x_min), int(y_min), int(x_max), int(y_max)),
                    "mask": region_mask,
                }
            )
            region_id += 1

        if not regions:
            regions.append(
                {
                    "region_id": 0,
                    "label": "whole-image",
                    "crop_image": image,
                    "bbox": (0, 0, img_w, img_h),
                    "mask": None,
                }
            )

        return regions
