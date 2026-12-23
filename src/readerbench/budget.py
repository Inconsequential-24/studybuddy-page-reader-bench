"""Estimate wall-clock time before committing GPU hours."""
from __future__ import annotations


def estimate(latency_s: dict[str, float], n_pages: int, n_conditions: int, n_direct_q: int = 0,
             direct_s: float = 2.0):
    rows = []
    for m, s in latency_s.items():
        read_h = s * n_pages * n_conditions / 3600
        direct_h = direct_s * n_direct_q / 3600 if n_direct_q else 0
        rows.append({"reader": m, "read_hours": round(read_h, 2), "direct_hours": round(direct_h, 2),
                     "total_hours": round(read_h + direct_h, 2)})
    return rows
