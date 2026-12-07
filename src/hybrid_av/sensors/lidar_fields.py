"""LiDAR `ring` and per-point `time` from CARLA per-channel counts and sweep wedges."""

from collections.abc import Sequence
from itertools import pairwise

import numpy as np

LIDAR_DTYPE = np.dtype(
    {
        "names": ["x", "y", "z", "intensity", "ring", "time"],
        "formats": ["<f4", "<f4", "<f4", "<f4", "<u2", "<f4"],
        "offsets": [0, 4, 8, 12, 16, 20],
        "itemsize": 24,
    }
)


def ring_from_counts(counts: Sequence[int]) -> np.ndarray:
    return np.repeat(np.arange(len(counts), dtype=np.uint16), counts)


def assemble_sweep(
    wedges: Sequence[tuple[float, np.ndarray, Sequence[int]]],
) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    stamps = [w[0] for w in wedges]
    if any(b <= a for a, b in pairwise(stamps)):
        raise ValueError("wedge stamps must be strictly increasing")
    rings = []
    for _, pts, counts in wedges:
        if sum(counts) != len(pts):
            raise ValueError(f"channel counts sum to {sum(counts)}, wedge has {len(pts)} points")
        rings.append(ring_from_counts(counts))
    pts = np.concatenate([w[1] for w in wedges]).astype(np.float32, copy=False)
    time = np.concatenate([np.full(len(w[1]), w[0] - stamps[0]) for w in wedges]).astype(np.float32)
    return stamps[0], pts, np.concatenate(rings), time
