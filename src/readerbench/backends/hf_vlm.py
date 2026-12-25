"""Local open-weight vision-language models through transformers (needs a GPU for real runs).

Works with any model that AutoModelForImageTextToText supports and that ships a chat template
accepting {"type": "image"} content, which covers Qwen2.5-VL and Gemma 3 in transformers >= 4.50.
"""
from __future__ import annotations

import time

from .base import Backend, GenResult


def pick_device_map(torch):
    """Apple GPUs share system memory, where "auto" can spill weights to disk, so place them all on mps."""
    if not torch.cuda.is_available() and torch.backends.mps.is_available():
        return {"": "mps"}
    return "auto"


class HFVLMBackend(Backend):
    def __init__(self, model_id: str, load_4bit: bool = False, max_pixels: int | None = 1003520):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.torch = torch
        self.name = f"hf:{model_id}"
        kw = {}
        if load_4bit:
            from transformers import BitsAndBytesConfig

            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_quant_type="nf4")
        else:
            kw["torch_dtype"] = torch.float16  # T4 GPUs have no bfloat16
        self.model = AutoModelForImageTextToText.from_pretrained(model_id, device_map=pick_device_map(torch), **kw)
        pkw = {}
        if max_pixels and "qwen" in model_id.lower():
            pkw["max_pixels"] = max_pixels  # caps image tokens so a T4 does not run out of memory
        self.processor = AutoProcessor.from_pretrained(model_id, **pkw)

    def generate(self, prompt, image=None, max_new_tokens=1536, json_mode=False):
        content = []
        if image is not None:
            content.append({"type": "image", "image": image})
        content.append({"type": "text", "text": prompt})
        messages = [{"role": "user", "content": content}]
        inputs = self.processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt"
        ).to(self.model.device)
        n_in = int(inputs["input_ids"].shape[1])
        if self.torch.cuda.is_available():
            self.torch.cuda.synchronize()
        t0 = time.perf_counter()
        with self.torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        if self.torch.cuda.is_available():
            self.torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        gen = out[:, n_in:]
        text = self.processor.batch_decode(gen, skip_special_tokens=True)[0]
        return GenResult(text=text, latency_s=dt, in_tokens=n_in, out_tokens=int(gen.shape[1]))
