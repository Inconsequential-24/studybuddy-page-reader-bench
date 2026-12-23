"""Backend interface: every model, hosted or local, is called through generate()."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class GenResult:
    text: str
    latency_s: float
    in_tokens: int | None = None
    out_tokens: int | None = None


class Backend:
    name = "base"

    def generate(self, prompt: str, image=None, max_new_tokens: int = 1536, json_mode: bool = False) -> GenResult:
        raise NotImplementedError
