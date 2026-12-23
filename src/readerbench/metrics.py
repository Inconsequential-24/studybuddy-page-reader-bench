"""Answer scoring: ANLS (DocVQA, InfographicVQA), relaxed accuracy (ChartQA), multiple choice."""
from __future__ import annotations

import re


def _norm(s: str) -> str:
    return " ".join(str(s).lower().strip().split())


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def anls(pred: str, golds: list[str], tau: float = 0.5) -> float:
    """Average Normalized Levenshtein Similarity for one question (max over gold answers)."""
    p = _norm(pred)
    best = 0.0
    for g in golds:
        g = _norm(g)
        denom = max(len(p), len(g))
        nl = 0.0 if denom == 0 else levenshtein(p, g) / denom
        best = max(best, 1.0 - nl if nl < tau else 0.0)
    return best


def _to_float(s: str):
    t = str(s).strip().replace(",", "").replace("$", "")
    pct = t.endswith("%")
    t = t.rstrip("%").strip()
    try:
        return float(t), pct
    except ValueError:
        return None, False


def relaxed_accuracy(pred: str, golds: list[str], tol: float = 0.05) -> float:
    """ChartQA metric: numeric answers may differ by up to 5 percent, others must match exactly."""
    for g in golds:
        pf, _ = _to_float(pred)
        gf, _ = _to_float(g)
        if pf is not None and gf is not None:
            if gf == 0:
                ok = pf == 0
            else:
                ok = abs(pf - gf) / abs(gf) <= tol
            if ok:
                return 1.0
        elif _norm(pred) == _norm(g):
            return 1.0
    return 0.0


def parse_choice(pred: str, options: list[str]):
    """Map free text from a model to an option letter, or None."""
    s = (pred or "").strip()
    m = re.fullmatch(r"\(?([A-Za-z])\)?[.:]?", s)
    if m and ord(m.group(1).upper()) - 65 < len(options):
        return m.group(1).upper()
    m = re.match(r"^\(?([A-F])[\).:\s]", s + " ")
    if m and ord(m.group(1)) - 65 < len(options):
        return m.group(1)
    for i, o in enumerate(options):
        if _norm(o) == _norm(s):
            return chr(65 + i)
    return None


def score_question(q: dict, pred: str) -> float:
    kind = q["type"]
    if kind == "mc":
        letter = parse_choice(pred, q["options"])
        return 1.0 if letter is not None and ord(letter) - 65 == q["answer_idx"] else 0.0
    if kind == "chartqa":
        return relaxed_accuracy(pred, q["answers"])
    return anls(pred, q["answers"])
