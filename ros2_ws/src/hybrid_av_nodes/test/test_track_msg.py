"""Extended Track.msg conversions and track markers (pure core, SimpleNamespace messages)."""

import math

import numpy as np
import pytest
from hybrid_av_nodes import convert as C
from msgns import track, track_array

from hybrid_av.types import ObjectClass, ObjectState, TrackDetail


def _detail(v=8.0, yaw=0.4, tid=3, cls=ObjectClass.CAR):
    obj = ObjectState(id=tid, cls=cls, x=1.0, y=2.0, z=0.7, yaw=yaw, length=4.5, width=2.0, height=1.5,
                      vx=v * math.cos(yaw), vy=v * math.sin(yaw), pos_cov=np.eye(2) * 0.2)  # fmt: skip
    P = np.diag([0.2, 0.2, 0.1, 0.3, 0.05, 0.02, 0.4]) + 0.01
    x = np.array([1.0, 2.0, 0.7, v, yaw, 0.12, -0.5])
    return TrackDetail(obj, x, (P + P.T) / 2, np.array([0.2, 0.3, 0.5]), 0.83, True)


def _roundtrip(details):
    m = track_array()
    C.fill_track_details(m, details, track)
    return m, C.details_from_track_array(m)


def test_track_msg_roundtrip():
    d = _detail()
    m, (b,) = _roundtrip([d])
    assert m.tracks[0].coasting is True and len(m.tracks[0].cov) == 49
    np.testing.assert_allclose(b.x, d.x, atol=1e-6)
    np.testing.assert_allclose(b.P, d.P, atol=1e-6)
    np.testing.assert_allclose(b.mu, d.mu, atol=1e-6)
    assert b.score == np.float32(d.score) and b.coasting and b.obj.id == 3


def test_pedestrian_zero_speed_cov_finite():
    d = _detail(v=0.0, yaw=1.1, cls=ObjectClass.PEDESTRIAN)
    _, (b,) = _roundtrip([d])
    assert np.isfinite(b.P).all() and np.isfinite(b.x).all()
    assert b.x[3] == 0.0 and b.x[4] == np.float32(1.1)


def test_markers_one_arrow_per_track():
    m, _ = _roundtrip([_detail(tid=1), _detail(tid=2, v=0.0)])
    ms = C.track_markers(m, C.ns_marker)
    by = lambda ns: [k for k in ms if k.ns == ns]
    assert len(by("arrow")) == len(by("box")) == len(by("text")) == 2
    a = by("arrow")[0]
    assert a.type == 0
    assert math.hypot(a.points[1].x - a.points[0].x, a.points[1].y - a.points[0].y) == (
        pytest.approx(8.0, abs=1e-5)
    )
    assert "8.0" in by("text")[0].text and by("box")[0].type == 1 and by("text")[0].type == 9


def test_filter_param_cv_publishes_legacy_fields_unchanged():
    ds = [_detail()]
    a, b = track_array(), track_array()
    C.fill_track_array(a, [d.obj for d in ds], track)
    C.fill_track_details(b, ds, track)
    for ta, tb in zip(a.tracks, b.tracks):
        for f in ("id", "cls", "yaw", "pos_cov"):
            assert getattr(ta, f) == getattr(tb, f)
        assert vars(ta.position) == vars(tb.position) and vars(ta.velocity) == vars(tb.velocity)
