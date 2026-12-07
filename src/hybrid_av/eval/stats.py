"""Paired statistics for the benchmark (Plan/07-evaluation/benchmark-matrix.md section 5)."""

import math

import numpy as np
from scipy import stats


def paired_bootstrap_ci(a, b, n: int = 10_000, seed: int = 0, stat=np.median) -> tuple[float, float, float]:
    """(stat of a-b, lo, hi): 95 % percentile CI by resampling seeds; `lo` is also the one-sided 97.5 % lower bound."""
    d = np.asarray(a, float) - np.asarray(b, float)
    idx = np.random.default_rng(seed).integers(0, len(d), (n, len(d)))
    lo, hi = np.percentile(stat(d[idx], axis=1), [2.5, 97.5])
    return float(stat(d)), float(lo), float(hi)


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return math.nan, math.nan
    p, den = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / den, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (0.0 if k == 0 else c - h), (1.0 if k == n else c + h)


def wilcoxon_paired(a, b) -> float:
    d = np.asarray(a, float) - np.asarray(b, float)
    return 1.0 if not d.any() else float(stats.wilcoxon(a, b).pvalue)


def mcnemar_exact(a_success, b_success) -> float:
    a, b = np.asarray(a_success, bool), np.asarray(b_success, bool)
    n10, n01 = int((a & ~b).sum()), int((~a & b).sum())
    return 1.0 if n10 + n01 == 0 else float(stats.binomtest(min(n10, n01), n10 + n01, 0.5).pvalue)


def holm(pvals: list[float]) -> list[float]:
    m, out, run = len(pvals), [0.0] * len(pvals), 0.0
    for rank, i in enumerate(np.argsort(pvals)):
        run = max(run, min(1.0, (m - rank) * pvals[i]))
        out[i] = run
    return out
