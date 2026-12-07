"""scripts/replay_mapping.py pure parts: library costmaps (MappingCore, no ROS) and the node-versus-library compare."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "scripts"))
import replay_mapping as rm

from hybrid_av.mapping.config import MappingConfig
from hybrid_av.types import EgoState


def _scans(n=3):
    rng = np.random.default_rng(0)
    pts = np.c_[rng.uniform(2, 15, 400), rng.uniform(-5, 5, 400), rng.uniform(-1.8, 1.0, 400)]
    return [(i * 100_000_000, pts, EgoState(t=i * 0.1, x=0.5 * i, y=0.0, psi=0.0, vx=5.0, vy=0.0, r=0.0))
            for i in range(n)]  # fmt: skip


def test_library_costmaps_are_int8_per_scan_and_deterministic():
    a = rm.library_costmaps(_scans(), MappingConfig(), None)
    b = rm.library_costmaps(_scans(), MappingConfig(), None)
    assert [k for k, _ in a] == [0, 100_000_000, 200_000_000]
    assert all(g.dtype == np.int8 and g.ndim == 2 for _, g in a)
    assert all(np.array_equal(x[1], y[1]) for x, y in zip(a, b, strict=True))


def test_compare_matches_by_stamp_and_reports_max_diff():
    g = np.zeros((4, 4), np.int8)
    h = g.copy()
    h[1, 1] = 3
    r = rm.compare([(1, g), (2, h), (9, g)], [(1, g), (2, g)])
    assert r["n_common"] == 2 and r["max_abs_diff"] == 3 and r["pass"] is False
    assert rm.compare([(1, g)], [(1, g)])["pass"] is True
    assert rm.compare([(5, g)], [(1, g)])["pass"] is False  # nothing in common is not a pass
