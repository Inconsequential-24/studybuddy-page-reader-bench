"""Paper-ready plots from the summary tables (matplotlib, vector PDF)."""
from __future__ import annotations

from pathlib import Path


def make_figures(out: dict, results_dir: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figs = []
    pooled = [r for r in out["accuracy"] if r["source"].startswith("ALL") and r["method"].startswith("notes")]
    if pooled:
        labels = [f"{r['reader']}\n{r['cond']}" for r in pooled]
        y = [r["score"] for r in pooled]
        err = [[r["score"] - r["ci_lo"] for r in pooled], [r["ci_hi"] - r["score"] for r in pooled]]
        fig, ax = plt.subplots(figsize=(max(4, 0.9 * len(pooled)), 3.2))
        ax.bar(range(len(y)), y, yerr=err, capsize=3, color="0.55")
        ax.set_xticks(range(len(y)), labels, fontsize=7)
        ax.set_ylabel("Answer score from notes (0 to 1)")
        fig.tight_layout()
        p = results_dir / "fig_accuracy.pdf"
        fig.savefig(p)
        figs.append(p)
        plt.close(fig)
    lat = out["latency"]
    if lat:
        labels = [f"{r['reader']}\n{r['cond']}" for r in lat]
        fig, ax = plt.subplots(figsize=(max(4, 0.9 * len(lat)), 3.2))
        ax.bar(range(len(lat)), [r["mean_s"] for r in lat], color="0.55")
        ax.set_xticks(range(len(lat)), labels, fontsize=7)
        ax.set_ylabel("Mean seconds per page")
        fig.tight_layout()
        p = results_dir / "fig_latency.pdf"
        fig.savefig(p)
        figs.append(p)
        plt.close(fig)
    return figs
