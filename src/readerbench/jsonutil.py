"""Tolerant JSON extraction from model output."""
from __future__ import annotations

import json
import re

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def extract_json(text: str):
    """Parse a JSON object from model text. Returns (obj, strict) where strict means the
    whole text was valid JSON with no surrounding prose. obj is None if nothing parsed."""
    if text is None:
        return None, False
    s = text.strip()
    try:
        return json.loads(s), True
    except json.JSONDecodeError:
        pass
    unfenced = _FENCE.sub("", s).strip()
    try:
        return json.loads(unfenced), False
    except json.JSONDecodeError:
        pass
    a, b = s.find("{"), s.rfind("}")
    if a != -1 and b > a:
        try:
            return json.loads(s[a : b + 1]), False
        except json.JSONDecodeError:
            return None, False
    return None, False
