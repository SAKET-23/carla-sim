"""CARLA depth camera decoding. Pure numpy."""

import numpy as np


def decode_carla_depth(bgra: np.ndarray) -> np.ndarray:
    """(H,W,4) uint8 BGRA -> (H,W) float32 metres: (R + 256 G + 65536 B) / (2^24 - 1) * 1000."""
    b, g, r = (bgra[..., i].astype(np.float64) for i in range(3))
    return ((r + 256.0 * g + 65536.0 * b) / (2**24 - 1) * 1000.0).astype(np.float32)
