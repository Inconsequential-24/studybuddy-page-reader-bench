from __future__ import annotations

from .base import Backend, GenResult


def make_backend(spec: str, **opts) -> Backend:
    """spec: 'gemini:<model>' | 'hf:<hub id>' | 'hftext:<hub id>'. Heavy imports are lazy."""
    kind, _, name = spec.partition(":")
    if kind == "gemini":
        from .gemini import GeminiBackend
        return GeminiBackend(name, thinking_level=opts.get("thinking_level"))
    if kind == "hf":
        from .hf_vlm import HFVLMBackend
        return HFVLMBackend(name, load_4bit=opts.get("load_4bit", False),
                            max_pixels=opts.get("max_pixels", 1003520))
    if kind == "hftext":
        from .hf_text import HFTextBackend
        return HFTextBackend(name, load_4bit=opts.get("load_4bit", False))
    raise ValueError(f"unknown backend spec {spec!r}")
