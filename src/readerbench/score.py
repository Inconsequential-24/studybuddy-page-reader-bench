"""Aggregate results into tables: answer accuracy, format reliability, latency and cost."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .metrics import score_question


def _jsonl(path: Path):
    if not path.exists():
        return []
    return [json.loads(line) for line in open(path) if line.strip()]


def bootstrap_ci(page_scores: dict[str, list[float]], n_boot=1000, seed=0):
    """Mean and 95 percent CI over questions, resampling whole PAGES (questions on a page are not independent)."""
    pages = list(page_scores)
    if not pages:
        return float("nan"), float("nan"), float("nan")
    sums = np.array([sum(page_scores[p]) for p in pages], float)
    cnts = np.array([len(page_scores[p]) for p in pages], float)
    mean = sums.sum() / cnts.sum()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(pages), size=(n_boot, len(pages)))
    boots = sums[idx].sum(1) / cnts[idx].sum(1)
    return float(mean), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def collect(results_dir: Path, manifest: list[dict], models_cfg: dict | None = None):
    qmap = {q["qid"]: (p["page_id"], p["source"], q) for p in manifest for q in p["questions"]}
    out = {"accuracy": [], "reliability": [], "latency": []}
    price = {k: (v.get("price_in"), v.get("price_out")) for k, v in (models_cfg or {}).get("readers", {}).items()}

    for mdir in sorted(d for d in results_dir.iterdir() if d.is_dir()):
        model = mdir.name
        notes = [r for r in _jsonl(mdir / "notes.jsonl") if not r.get("error")]
        # reliability and latency per reader and condition
        by_cond = defaultdict(list)
        for r in notes:
            by_cond[r["cond"]].append(r)
        for cond, rs in by_cond.items():
            n = len(rs)
            lat = np.array([r["latency_s"] for r in rs])
            qs = [r["quote_support"] for r in rs if r.get("quote_support") is not None]
            ins = [r["in_tokens"] for r in rs if r.get("in_tokens")]
            outs = [r["out_tokens"] for r in rs if r.get("out_tokens")]
            pin, pout = price.get(model, (None, None))
            cost100 = None
            if pin is not None and pout is not None and ins and outs:
                cost100 = 100 * (np.mean(ins) * pin + np.mean(outs) * pout) / 1e6
            out["reliability"].append({
                "reader": model, "cond": cond, "pages": n,
                "valid_json": np.mean([r["valid_json"] for r in rs]),
                "strict_json": np.mean([r["strict_json"] for r in rs]),
                "schema_ok": np.mean([r["schema_ok"] for r in rs]),
                "quote_support": float(np.mean(qs)) if qs else None})
            out["latency"].append({
                "reader": model, "cond": cond, "pages": n, "mean_s": lat.mean(),
                "median_s": float(np.median(lat)), "p95_s": float(np.percentile(lat, 95)),
                "min_per_100_pages": lat.mean() * 100 / 60,
                "mean_out_tokens": float(np.mean(outs)) if outs else None,
                "usd_per_100_pages": cost100})
        # notes-to-answer accuracy
        ans = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))   # (answerer,cond)->source->page->scores
        for r in _jsonl(mdir / "answers.jsonl"):
            if r.get("error") or r["qid"] not in qmap:
                continue
            page_id, source, q = qmap[r["qid"]]
            ans[(r["answerer"], r["cond"])][source][page_id].append(score_question(q, r["pred"]))
        for (answerer, cond), srcs in ans.items():
            _emit_accuracy(out, model, f"notes→{answerer}", cond, srcs)
        # direct-image baseline
        dr = defaultdict(lambda: defaultdict(list))
        for r in _jsonl(mdir / "direct.jsonl"):
            if r.get("error") or r["qid"] not in qmap:
                continue
            page_id, source, q = qmap[r["qid"]]
            dr[source][page_id].append(score_question(q, r["pred"]))
        if dr:
            _emit_accuracy(out, model, "direct image QA", "image", dr)
    return out


def _emit_accuracy(out, model, method, cond, srcs):
    allp = defaultdict(list)
    for source, pages in srcs.items():
        m, lo, hi = bootstrap_ci(pages)
        out["accuracy"].append({"reader": model, "method": method, "cond": cond, "source": source,
                                "n_questions": sum(len(v) for v in pages.values()),
                                "score": m, "ci_lo": lo, "ci_hi": hi})
        for p, v in pages.items():
            allp[p] += v
    m, lo, hi = bootstrap_ci(allp)
    out["accuracy"].append({"reader": model, "method": method, "cond": cond, "source": "ALL (pooled)",
                            "n_questions": sum(len(v) for v in allp.values()),
                            "score": m, "ci_lo": lo, "ci_hi": hi})


def to_markdown(rows: list[dict]) -> str:
    if not rows:
        return "_no data_\n"
    cols = list(rows[0])
    def f(v):
        if v is None:
            return ""
        return f"{v:.3f}" if isinstance(v, float) else str(v)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(f(r[c]) for c in cols) + " |" for r in rows]
    return "\n".join(lines) + "\n"


def write_reports(out: dict, results_dir: Path):
    import csv

    md = ["# Results\n"]
    for name, rows in out.items():
        md.append(f"## {name}\n")
        md.append(to_markdown(rows))
        if rows:
            with open(results_dir / f"{name}.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
    (results_dir / "summary.md").write_text("\n".join(md))
