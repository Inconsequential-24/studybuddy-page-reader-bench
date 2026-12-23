"""Local text-only model used as the answerer (Model Y)."""
from __future__ import annotations

import time

from .base import Backend, GenResult


class HFTextBackend(Backend):
    def __init__(self, model_id: str, load_4bit: bool = False):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.name = f"hf:{model_id}"
        kw = {}
        if load_4bit:
            from transformers import BitsAndBytesConfig

            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_quant_type="nf4")
        else:
            kw["torch_dtype"] = torch.float16
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForCausalLM.from_pretrained(model_id, device_map="auto", **kw)

    def generate(self, prompt, image=None, max_new_tokens=64, json_mode=False):
        if image is not None:
            raise ValueError("text-only backend")
        ids = self.tok.apply_chat_template([{"role": "user", "content": prompt}],
                                           add_generation_prompt=True, return_tensors="pt",
                                           return_dict=True).to(self.model.device)
        n_in = int(ids["input_ids"].shape[1])
        t0 = time.perf_counter()
        with self.torch.inference_mode():
            out = self.model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False)
        dt = time.perf_counter() - t0
        gen = out[:, n_in:]
        return GenResult(text=self.tok.batch_decode(gen, skip_special_tokens=True)[0],
                         latency_s=dt, in_tokens=n_in, out_tokens=int(gen.shape[1]))
