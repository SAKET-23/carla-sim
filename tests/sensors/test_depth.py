import numpy as np
import pytest

from hybrid_av.sensors.depth import decode_carla_depth


def test_depth_decode_matches_docs():
    px = np.array([[[0, 0, 255, 255], [255, 255, 255, 255]]], np.uint8)  # (B, G, R, A)
    d = decode_carla_depth(px)
    assert d.dtype == np.float32 and d.shape == (1, 2)
    assert d[0, 0] == pytest.approx(255 / 16777215 * 1000)
    assert d[0, 0] == pytest.approx(0.0152, abs=1e-4)
    assert d[0, 1] == pytest.approx(1000.0)
