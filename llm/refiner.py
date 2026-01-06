from typing import Optional
import os
import requests

class CaptionRefiner:
    """
    Refine captions with different LLM backends.
    backends: "none" | "ollama" | "openai" | "hf"
    - hf: local Hugging Face model via transformers (supports 8/4-bit if bitsandbytes installed)
    """
    def __init__(self, backend: str = "hf", model: str = "Qwen/Qwen2.5-1.5B-Instruct", openai_key: Optional[str] = None):
        self.backend = backend
        self.model = model
        self.openai_key = openai_key or os.getenv("OPENAI_API_KEY")
        self._hf_pipe = None
        if backend == "hf":
            self._init_hf()

    # ---------- Common ----------
    def refine(self, detected_summary: str, raw_caption: str) -> str:
        if self.backend == "ollama":
            return self._refine_ollama(detected_summary, raw_caption)
        if self.backend == "openai":
            return self._refine_openai(detected_summary, raw_caption)
        if self.backend == "hf":
            return self._refine_hf(detected_summary, raw_caption)
        return raw_caption

    def _prompt(self, detected_summary: str, raw_caption: str) -> str:
        return (
            "Rewrite the caption as ONE sentence (<= 18 words). "
            "Use ONLY the detected object names and counts. "
            "Do NOT infer room type, mood, brand, or anything not detected.\n"
            f"Detected: {detected_summary or 'none'}\n"
            f"Original: {raw_caption}\n"
            "Improved:"
        )


    # ---------- Ollama local ----------
    def _refine_ollama(self, detected_summary: str, raw_caption: str) -> str:
        try:
            resp = requests.post(
                "http://localhost:11434/api/generate",
                json={"model": self.model, "prompt": self._prompt(detected_summary, raw_caption), "options": {"temperature": 0.2}}
            )
            resp.raise_for_status()
            try:
                chunks = [
                    (line.get("response", "") if isinstance(line, dict) else "")
                    for line in resp.json()
                ]
                text = "".join(chunks)
            except Exception:
                text = resp.text
            return text.strip() if text else raw_caption
        except Exception:
            return raw_caption

    # ---------- OpenAI API ----------
    def _refine_openai(self, detected_summary: str, raw_caption: str) -> str:
        try:
            from openai import OpenAI
            client = OpenAI(api_key=self.openai_key)
            completion = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": self._prompt(detected_summary, raw_caption)}],
                temperature=0.2,
                max_tokens=80,
            )
            return completion.choices[0].message.content.strip()
        except Exception:
            return raw_caption

    # ---------- Hugging Face local ----------
    def _init_hf(self):
        """GPU first (fp16), CPU fallback. No 4-bit to avoid .to() errors."""
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

        use_cuda = torch.cuda.is_available()

        self._hf_tok = AutoTokenizer.from_pretrained(self.model, use_fast=True)

        model_kwargs = dict(
            device_map="auto" if use_cuda else {"": "cpu"},
            torch_dtype=torch.float16 if use_cuda else torch.float32,
            low_cpu_mem_usage=True,
        )

        # IMPORTANT: do NOT pass quantization_config here
        self._hf_model = AutoModelForCausalLM.from_pretrained(self.model, **model_kwargs)

        self._hf_pipe = pipeline(
            "text-generation",
            model=self._hf_model,
            tokenizer=self._hf_tok,
            max_new_tokens=80,
            do_sample=False,
        )

    def _refine_hf(self, detected_summary: str, raw_caption: str) -> str:
        try:
            prompt = self._prompt(detected_summary, raw_caption)
            out = self._hf_pipe(prompt)[0]["generated_text"]
            if "Improved:" in out:
                return out.split("Improved:")[-1].strip()
            return out.strip()
        except Exception:
            return raw_caption
