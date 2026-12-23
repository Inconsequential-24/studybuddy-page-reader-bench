"""Hosted Gemini models through the google-genai SDK. Needs GEMINI_API_KEY in the environment."""
from __future__ import annotations

import io
import os
import random
import time

from .base import Backend, GenResult


class GeminiBackend(Backend):
    def __init__(self, model: str, thinking_level: str | None = None, max_retries: int = 6):
        from google import genai  # lazy: only needed for hosted runs
        from google.genai import types

        key = os.environ.get("GEMINI_API_KEY")
        if not key:
            raise RuntimeError("Set GEMINI_API_KEY before using a gemini: model.")
        self.client = genai.Client(api_key=key)
        self.types = types
        self.model = model
        self.name = f"gemini:{model}"
        self.thinking_level = thinking_level
        self.max_retries = max_retries

    def _config(self, max_new_tokens, json_mode):
        kw = dict(temperature=0.0, max_output_tokens=max_new_tokens)
        if json_mode:
            kw["response_mime_type"] = "application/json"
        if self.thinking_level:
            try:
                kw["thinking_config"] = self.types.ThinkingConfig(thinking_level=self.thinking_level)
            except Exception as e:  # SDK without thinking_level: say so instead of silently ignoring
                raise RuntimeError(f"This google-genai version rejects thinking_level: {e}")
        return self.types.GenerateContentConfig(**kw)

    def generate(self, prompt, image=None, max_new_tokens=1536, json_mode=False):
        parts = []
        if image is not None:
            buf = io.BytesIO()
            image.save(buf, format="PNG")
            parts.append(self.types.Part.from_bytes(data=buf.getvalue(), mime_type="image/png"))
        parts.append(prompt)
        cfg = self._config(max_new_tokens, json_mode)
        for attempt in range(self.max_retries):
            t0 = time.perf_counter()
            try:
                resp = self.client.models.generate_content(model=self.model, contents=parts, config=cfg)
                dt = time.perf_counter() - t0  # latency of the successful call only
                um = getattr(resp, "usage_metadata", None)
                return GenResult(
                    text=resp.text or "",
                    latency_s=dt,
                    in_tokens=getattr(um, "prompt_token_count", None),
                    out_tokens=getattr(um, "candidates_token_count", None),
                )
            except Exception as e:
                msg = str(e)
                retryable = any(c in msg for c in ("429", "500", "502", "503", "504", "RESOURCE_EXHAUSTED", "UNAVAILABLE"))
                if not retryable or attempt == self.max_retries - 1:
                    raise
                time.sleep(min(60, 2 ** attempt) + random.random())
