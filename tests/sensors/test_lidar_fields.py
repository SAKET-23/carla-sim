import numpy as np
import pytest

from hybrid_av.sensors.lidar_fields import LIDAR_DTYPE, assemble_sweep, ring_from_counts


def _wedge(stamp, n=20, channels=4, seed=0):
    rng = np.random.default_rng(seed)
    counts = [n // channels] * channels
    return stamp, rng.normal(size=(n, 4)).astype(np.float32), counts


def test_ring_exact_with_dropped_points():
    counts = np.random.default_rng(1).integers(0, 50, 64)
    counts[[3, 10]] = 0
    np.testing.assert_array_equal(ring_from_counts(counts), np.repeat(np.arange(64), counts))
    assert ring_from_counts(counts).dtype == np.uint16


def test_ring_counts_sum_mismatch_raises():
    s, p, _ = _wedge(0.0)
    with pytest.raises(ValueError):
        assemble_sweep([(s, p, [1, 2, 3])])


def test_stamps_not_increasing_raises():
    with pytest.raises(ValueError):
        assemble_sweep([_wedge(0.1), _wedge(0.1)])


def test_time_zero_for_single_wedge():
    stamp, pts, ring, time = assemble_sweep([_wedge(1.25)])
    assert stamp == 1.25 and len(pts) == len(ring) == len(time) and not time.any()


def test_time_piecewise_constant_per_wedge():
    sizes = [8, 12, 16, 4, 20, 8, 8, 12, 4, 16, 8][:10]
    wedges = [_wedge(i * 0.005, n=n, seed=i) for i, n in enumerate(sizes)]
    _, _, _, time = assemble_sweep(wedges)
    vals, reps = np.unique(time, return_counts=True)
    np.testing.assert_allclose(vals, np.arange(10) * 0.005, atol=1e-6)
    np.testing.assert_array_equal(reps, sizes)
    assert time.dtype == np.float32


@pytest.mark.parametrize("n,dt,expect", [(10, 0.005, 0.045), (5, 0.01, 0.04)])
def test_time_max_is_sweep_period_minus_dt(n, dt, expect):
    _, _, _, time = assemble_sweep([_wedge(i * dt, seed=i) for i in range(n)])
    assert time.max() == pytest.approx(expect, abs=1e-6)


def test_wedges_cover_360_deg():
    rng = np.random.default_rng(0)
    wedges = []
    for i in range(10):
        az = np.deg2rad(rng.uniform(36 * i, 36 * (i + 1), 40))
        pts = np.column_stack([np.cos(az), np.sin(az), np.zeros(40), np.ones(40)]).astype(np.float32)
        wedges.append((i * 0.005, pts, [10] * 4))
    _, pts, _, _ = assemble_sweep(wedges)
    az = np.rad2deg(np.arctan2(pts[:, 1], pts[:, 0])) % 360
    assert all(((az >= 36 * i) & (az < 36 * (i + 1))).any() for i in range(10))


def test_lidar_dtype_layout():
    assert LIDAR_DTYPE.itemsize == 24
    assert [LIDAR_DTYPE.fields[n][1] for n in ("x", "y", "z", "intensity", "ring", "time")] == [
        0,
        4,
        8,
        12,
        16,
        20,
    ]
