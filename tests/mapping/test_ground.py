import numpy as np
import pytest

from hybrid_av.mapping.ground import segment_ground

NRING, NAZ = 16, 180
H = 1.7  # sensor height above ground


def scene(slope_deg=0.0, kerb_at=None, kerb_h=0.15, wall_at=None):
    """Ring r hits flat ground at range 3 + 0.5 r (ring index grows with range)."""
    az = np.linspace(-np.pi, np.pi, NAZ, endpoint=False)
    pts, ring = [], []
    for r in range(NRING):
        rng = 3.0 + 0.5 * r
        z = -H + np.tan(np.radians(slope_deg)) * rng
        if kerb_at is not None and rng >= kerb_at:
            z += kerb_h
        zz = np.full(NAZ, z)
        pts.append(np.c_[rng * np.cos(az), rng * np.sin(az), zz])
        ring.append(np.full(NAZ, r))
    pts, ring = np.vstack(pts), np.concatenate(ring)
    if wall_at is not None:  # vertical wall, one point per ring
        n = np.arange(NRING)
        w = np.c_[np.full(NRING, wall_at), np.zeros(NRING), -H + 0.3 + 0.2 * n]
        pts, ring = np.vstack([pts, w]), np.concatenate([ring, n])
    return pts, ring.astype(np.uint16)


def test_flat_plane_all_ground():
    p, r = scene()
    assert segment_ground(p, r).all()


def test_kerb_is_not_ground():
    p, r = scene(kerb_at=6.0)
    m = segment_ground(p, r)
    rng = np.hypot(p[:, 0], p[:, 1])
    assert m[rng < 5.9].all()
    assert not m[np.abs(rng - 6.0) < 0.1].any()  # the kerb face (first point up the step)


def test_pavement_beyond_kerb_is_ground():
    p, r = scene(kerb_at=6.0)
    m = segment_ground(p, r)
    rng = np.hypot(p[:, 0], p[:, 1])
    assert m[rng > 7.1].all()


def test_slope_10deg_with_realistic_ring_spacing():
    az = np.linspace(-np.pi, np.pi, NAZ, endpoint=False)
    rng = np.cumsum(np.r_[3.0, 0.5 + 0.05 * np.arange(40) ** 1.2])  # >= 1 m near 20 m
    assert np.diff(rng)[np.searchsorted(rng, 20.0)] >= 1.0
    z = -H + np.tan(np.radians(10.0)) * rng
    p = np.vstack([np.c_[d * np.cos(az), d * np.sin(az), np.full(NAZ, zz)] for d, zz in zip(rng, z)])
    r = np.repeat(np.arange(len(rng)), NAZ).astype(np.uint16)
    assert segment_ground(p, r).all()


def test_slope_10deg_is_ground():
    p, r = scene(slope_deg=10.0)
    assert segment_ground(p, r).all()


def test_wall_not_ground():
    p, r = scene(wall_at=6.25)
    m = segment_ground(p, r)
    n = len(p) - NRING
    assert m[:n].all()
    assert not m[n + 1 :].any()  # all wall points above the lowest are non-ground


def test_without_ring_falls_back_to_grid_fit():
    p, r = scene()
    a, b = segment_ground(p, r), segment_ground(p, None)
    assert abs(a.mean() - b.mean()) <= 0.02


def test_empty_input_returns_empty_mask():
    m = segment_ground(np.zeros((0, 3)), None)
    assert m.shape == (0,) and m.dtype == bool
    assert segment_ground(np.zeros((0, 3)), np.zeros(0, np.uint16)).shape == (0,)


def test_ring_dtype_uint16_accepted():
    p, r = scene()
    assert r.dtype == np.uint16
    assert segment_ground(p, r).all()


def test_lying_pedestrian_top_is_not_ground():
    az = np.linspace(-np.pi, np.pi, NAZ, endpoint=False)
    rng = np.cumsum(np.r_[3.0, 0.5 + 0.05 * np.arange(40) ** 1.2])
    on = (rng >= 8.0) & (rng <= 11.5)  # 0.3 m high, 3.5 m long object, rings 1.5 m apart
    assert on.sum() >= 2
    z = -H + 0.3 * on
    p = np.vstack([np.c_[d * np.cos(az), d * np.sin(az), np.full(NAZ, zz)] for d, zz in zip(rng, z)])
    r = np.repeat(np.arange(len(rng)), NAZ).astype(np.uint16)
    m = segment_ground(p, r)
    assert not m[np.repeat(on, NAZ)].any()
    assert m[np.repeat(rng > 11.6, NAZ)].all()


def planar_slope_scene(slope_deg, max_range=30.0, n_az=360, az_dir=0.0):
    """E3 scene: multi-beam LiDAR at 1.9 m above the plane z = tan(slope) * (x cos az_dir + y sin az_dir)."""
    az = np.linspace(-np.pi, np.pi, n_az, endpoint=False)
    el = np.radians(np.linspace(-24.0, 2.0, 32))
    A, E = np.meshgrid(az, el)
    d = np.stack([np.cos(E) * np.cos(A), np.cos(E) * np.sin(A), np.sin(E)], -1).reshape(-1, 3)
    ring = np.repeat(np.arange(32), n_az).astype(np.uint16)
    n = np.array(
        [
            -np.tan(np.radians(slope_deg)) * np.cos(az_dir),
            -np.tan(np.radians(slope_deg)) * np.sin(az_dir),
            1.0,
        ]
    )
    den = d @ n
    t = np.full(len(d), np.inf)
    ok = den < 0
    t[ok] = -1.9 / den[ok]
    m = t <= max_range
    return d[m] * t[m, None], ring[m]


@pytest.mark.parametrize(
    "deg",
    [
        3,
        5,
        10,
        pytest.param(
            15,
            marks=pytest.mark.xfail(
                strict=True, reason="ground fraction < 0.99 vs 0.99: 15 deg exceeds the 10 deg slope limit"
            ),
        ),
    ],
)
@pytest.mark.parametrize("az_dir", [0.0, np.pi / 2, np.pi])  # uphill ahead, to the side, behind
def test_slope_10deg_is_ground_e3_planar_30m(deg, az_dir):
    p, r = planar_slope_scene(deg, az_dir=az_dir)
    assert segment_ground(p, r).mean() >= 0.99


def test_ground_is_stable_under_ulp_noise_on_azimuth_bin_edges():
    # planar_slope_scene puts every azimuth on a bin edge; 1-ulp noise (another libm) must not move points between columns
    p, r = planar_slope_scene(10, az_dir=np.pi / 2)
    base = segment_ground(p, r)
    noise = np.random.default_rng(0)
    for _ in range(10):
        assert np.array_equal(segment_ground(p * (1 + noise.normal(0, 1e-15, p.shape)), r), base)
