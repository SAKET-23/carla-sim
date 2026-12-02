"""Per-node and per-stage latency table from NodeHealth rows (02-architecture.md section 7)."""

import itertools
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

CRITICAL_PATH_MS = 80.0


@dataclass(frozen=True, slots=True)
class HealthRow:
    node: str
    stamp_ns: int
    recv_ns: int
    period_ms: float
    compute_ms: float
    misses: int


def _pct(x: Sequence[float]) -> tuple[float | None, float | None]:
    if len(x) == 0:
        return None, None
    return float(np.percentile(x, 50)), float(np.percentile(x, 99))


def _join(a: Mapping[int, int], b: Mapping[int, int]) -> tuple[list[float], int]:
    """Receive-time differences (ms) of stamps seen at both nodes; unmatched = stamps of `a` missing in `b`."""
    d = [(b[s] - r) / 1e6 for s, r in a.items() if s in b]
    return d, len(a) - len(d)


def latency_table(rows: Sequence[HealthRow], chain: Sequence[str], budgets: Mapping[str, float]) -> dict:
    by_node: dict[str, list[HealthRow]] = {}
    for r in sorted(rows, key=lambda r: r.recv_ns):
        by_node.setdefault(r.node, []).append(r)
    nodes = {}
    for name, rs in by_node.items():
        periods = [r.period_ms for r in rs if not math.isnan(r.period_ms)]
        comp = [r.compute_ms for r in rs]
        p50, p99 = _pct(comp)
        budget = budgets.get(name)
        nodes[name] = {
            "n": len(rs),
            "rate_hz": 1000.0 / float(np.median(periods)) if periods else None,
            "compute_p50_ms": p50,
            "compute_p99_ms": p99,
            "deadline_misses": rs[-1].misses,
            "budget_ms": budget,
            "share_over_budget": float(np.mean([c > budget for c in comp])) if budget is not None else None,
        }
    recv: dict[str, dict[int, int]] = {n: {} for n in chain}
    for n in chain:
        for r in by_node.get(n, []):
            recv[n].setdefault(r.stamp_ns, r.recv_ns)  # first receive wins, as in eval_bag.py
    stages = {}
    for a, b in itertools.pairwise(chain):
        d, unmatched = _join(recv[a], recv[b])
        stages[f"{a}->{b}"] = dict(zip(("stage_p50_ms", "stage_p99_ms"), _pct(d))) | {"unmatched": unmatched}
    e2e = {"p50_ms": None, "p99_ms": None, "within_80ms_p99": False}
    if len(chain) >= 2:
        d, _ = _join(recv[chain[0]], recv[chain[-1]])
        p50, p99 = _pct(d)
        e2e = {"p50_ms": p50, "p99_ms": p99, "within_80ms_p99": p99 is not None and p99 < CRITICAL_PATH_MS}
    return {"nodes": nodes, "stages": stages, "end_to_end": e2e}
