import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from hybrid_av.localization.gnss import dropout_mask, gnss_to_map

ROOT = Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location("gnss_denied", ROOT / "scripts/gnss_denied.py")
gnss_denied = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(gnss_denied)

R = 6378137.0
ORIGIN = (48.0, 11.0, 500.0)


def test_mask_removes_exact_span():
    arc = np.linspace(0.0, 1000.0, 1001)
    m = dropout_mask(arc, [(100.0, 400.0)])
    assert m.dtype == bool
    assert np.array_equal(~m, (arc >= 100.0) & (arc < 400.0))
    assert (~m).sum() == 300


def test_mask_multiple_spans_and_none():
    arc = np.arange(0.0, 100.0)
    assert dropout_mask(arc, []).all()
    assert (~dropout_mask(arc, [(10, 20), (50, 60)])).sum() == 20


def test_roundtrip_origin():
    assert np.allclose(gnss_to_map(*ORIGIN, ORIGIN), 0.0, atol=1e-6)


def test_gnss_flip_sign():
    # CARLA y points south; the library flips it, so north of the origin is +y and east is +x in the map frame
    north = gnss_to_map(ORIGIN[0] + 1e-4, ORIGIN[1], ORIGIN[2], ORIGIN)
    east = gnss_to_map(ORIGIN[0], ORIGIN[1] + 1e-4, ORIGIN[2], ORIGIN)
    assert north[1] > 5.0 and abs(north[0]) < 1e-6
    assert east[0] > 5.0 and abs(east[1]) < 1e-6
    assert gnss_to_map(*ORIGIN[:2], ORIGIN[2] + 3.0, ORIGIN)[2] == pytest.approx(3.0)


def test_scale_is_mercator_at_reference_latitude():
    # 1e-4 deg of longitude at the reference latitude, CARLA's scaled-Mercator metres
    east = gnss_to_map(ORIGIN[0], ORIGIN[1] + 1e-4, ORIGIN[2], ORIGIN, ref_lat=0.0)
    assert east[0] == pytest.approx(R * np.radians(1e-4), rel=1e-9)


def test_inverts_carla_geolocation():
    f = ROOT / "results/x0/geolocation_pairs.json"
    if not f.is_file():
        pytest.skip("results/x0/geolocation_pairs.json not written yet (X0 B2)")
    d = json.loads(f.read_text())
    ref = d.get("ref_lat", 0.0)
    pairs = d["pairs"]  # [{"xyz": [x, y, z] CARLA world, "geo": [lat, lon, alt]}, ...]
    o = pairs[0]
    for p in pairs[1:]:
        got = gnss_to_map(*p["geo"], o["geo"], ref_lat=ref)
        want = np.array(p["xyz"]) - np.array(o["xyz"])
        want[1] = -want[1]  # the library's y flip
        assert np.linalg.norm(got - want) < 0.01


class FakeGraph:
    def __init__(self):
        self.n = 0

    def add_gnss(self, t, xyz, cov=None):
        self.n += 1


def test_denied_span_adds_no_factor():
    arc = np.linspace(0.0, 1000.0, 1001)
    t = arc / 10.0
    xyz = np.zeros((len(arc), 3))
    mask = dropout_mask(arc, [(100.0, 400.0)])
    g, g_full = FakeGraph(), FakeGraph()
    gnss_denied.feed_gnss(g, t, xyz, mask)
    gnss_denied.feed_gnss(g_full, t, xyz, np.ones_like(mask))
    assert g_full.n - g.n == 300  # the span adds nothing, not a large-sigma factor
    assert g.n == mask.sum()


def test_span_errors():
    arc = np.linspace(0.0, 1000.0, 1001)
    est = np.c_[arc, np.zeros_like(arc)]
    gt = est.copy()
    err = 0.01 * np.clip(arc - 100.0, 0.0, 300.0)  # grows over the span, then stays
    est[:, 1] += err
    r = gnss_denied.span_errors(est, gt, arc, (100.0, 400.0))
    assert r["end_error_m"] == pytest.approx(3.0, abs=0.02)
    assert r["max_error_m"] == pytest.approx(3.0, abs=0.02)
