import torch
from PIL import Image
import numpy as np
from transformers import CLIPModel, CLIPProcessor

class CLIPReRanker:
    def __init__(self, name: str = "openai/clip-vit-base-patch32"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = CLIPModel.from_pretrained(name).to(self.device).eval()
        self.proc = CLIPProcessor.from_pretrained(name)
        self.cands = {
            "book":   ["book", "closed laptop", "laptop", "tablet", "box"],
            "tv":     ["screen", "monitor", "tablet", "laptop", "tv"],
            "person": ["person", "robot", "figurine", "mannequin", "statue", "toy"],
        }

    @torch.inference_mode()
    def pick(self, rgb_np: np.ndarray, box, candidates):
        x1, y1, x2, y2 = map(int, box)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(rgb_np.shape[1], x2), min(rgb_np.shape[0], y2)
        crop = Image.fromarray(rgb_np[y1:y2, x1:x2])
        inputs = self.proc(text=candidates, images=crop, return_tensors="pt", padding=True).to(self.device)
        sims = self.model(**inputs).logits_per_image.squeeze(0)
        return candidates[int(torch.argmax(sims).item())]

    def rerank(self, image_bgr: np.ndarray, boxes: np.ndarray, labels: list[str]) -> list[str]:
        if len(labels) == 0:
            return labels
        rgb = image_bgr[:, :, ::-1]
        new_labels = labels[:]
        for i, lab in enumerate(labels):
            if lab in self.cands:
                new_labels[i] = self.pick(rgb, boxes[i], self.cands[lab])
        return new_labels
