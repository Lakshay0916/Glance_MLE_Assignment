"""FashionCLIP embedding wrapper.

Loaded via HF transformers (CLIPModel/CLIPProcessor) rather than the
`fashion-clip` pip package, since that package hardcodes cuda/cpu device
selection with no MPS path -- transformers lets us call .to("mps") directly.

Provides whole-image embeddings (used for the embedding-similarity half of
retrieval) and zero-shot classification against a fixed label list (used for
environment/formality tagging and as a garment-type fallback). Per-region
color tagging is a separate, non-CLIP concern -- see color_utils.py.
"""

import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

MODEL_NAME = "patrickjohncyh/fashion-clip"


class FashionCLIPEmbedder:
    def __init__(self, device=None):
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self.model = CLIPModel.from_pretrained(MODEL_NAME)
        self.processor = CLIPProcessor.from_pretrained(MODEL_NAME)
        self.model.to(self.device)
        self.model.eval()

    @staticmethod
    def _normalize(vectors: torch.Tensor) -> torch.Tensor:
        return vectors / vectors.norm(p=2, dim=-1, keepdim=True)

    def encode_image(self, images: Image.Image | list[Image.Image]) -> np.ndarray:
        """Return L2-normalized image embeddings, shape (N, D)."""
        single = isinstance(images, Image.Image)
        image_list = [images] if single else images
        image_list = [im.convert("RGB") if im.mode != "RGB" else im for im in image_list]

        inputs = self.processor(images=image_list, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        try:
            with torch.no_grad():
                features = self.model.get_image_features(**inputs).pooler_output
        except NotImplementedError:
            self.model.to("cpu")
            inputs = {k: v.to("cpu") for k, v in inputs.items()}
            with torch.no_grad():
                features = self.model.get_image_features(**inputs).pooler_output
            self.model.to(self.device)

        features = self._normalize(features).cpu().numpy()
        return features

    def encode_text(self, texts: str | list[str]) -> np.ndarray:
        """Return L2-normalized text embeddings, shape (N, D)."""
        single = isinstance(texts, str)
        text_list = [texts] if single else texts

        inputs = self.processor(
            text=text_list, return_tensors="pt", padding=True, truncation=True
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            features = self.model.get_text_features(**inputs).pooler_output

        features = self._normalize(features).cpu().numpy()
        return features

    def zero_shot_classify(
        self, image: Image.Image, candidate_labels: list[str]
    ) -> list[tuple[str, float]]:
        """Rank candidate_labels for one image, returned as (label, probability) desc."""
        image_emb = self.encode_image(image)  # (1, D)
        text_emb = self.encode_text(candidate_labels)  # (K, D)

        logits = (image_emb @ text_emb.T)[0]  # (K,)
        exp = np.exp(logits - logits.max())
        probs = exp / exp.sum()

        ranked = sorted(zip(candidate_labels, probs.tolist()), key=lambda x: x[1], reverse=True)
        return ranked
