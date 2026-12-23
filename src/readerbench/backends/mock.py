"""Deterministic backend for tests: a callable decides the reply."""
from __future__ import annotations

import time

from .base import Backend, GenResult


class MockBackend(Backend):
    def __init__(self, responder, name="mock"):
        self.responder = responder
        self.name = name

    def generate(self, prompt, image=None, max_new_tokens=1536, json_mode=False):
        t0 = time.perf_counter()
        text = self.responder(prompt, image)
        return GenResult(text=text, latency_s=time.perf_counter() - t0,
                         in_tokens=len(prompt.split()), out_tokens=len(str(text).split()))
