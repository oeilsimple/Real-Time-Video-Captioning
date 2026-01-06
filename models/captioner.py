from typing import Optional
import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForCausalLM

class GitCaptioner:
    def __init__(self, model_name: str = "microsoft/git-base", device: Optional[str] = None):
        self.processor = AutoProcessor.from_pretrained(model_name)
        dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)

    @torch.inference_mode()
    def generate(self, image_pil: Image.Image, hint: str = "", max_new_tokens: int = 24) -> str:
        prompt = hint.strip() if hint else "Describe the image in ONE short sentence."
        inputs = self.processor(images=image_pil, text=prompt, return_tensors="pt").to(self.device)
        out_ids = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)  # <- deterministic
        text = self.processor.batch_decode(out_ids, skip_special_tokens=True)[0]
        return text.strip()
