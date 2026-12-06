"""PredictedObject conversions and the prediction step (pure core, SimpleNamespace messages)."""

import math

import numpy as np
from hybrid_av_nodes import convert as C
from hybrid_av_nodes.prediction_core import predictions_for
from msgns import predicted_array, track, track_array

from hybrid_av.types import ObjectClass, ObjectState, TrackDetail


def _detail(tid=3, v=8.0, cls=ObjectClass.CAR):
    obj = ObjectState(id=tid, cls=cls, x=1.0, y=2.0, z=0.7, yaw=0.0, length=4.5, width=2.0, height=1.5,
                      vx=v, vy=0.0, pos_cov=np.eye(2) * 0.2)  # fmt: skip
    return TrackDetail(obj, np.array([1.0, 2.0, 0.7, v, 0.0, 0.0, 0.0]), np.eye(7) * 0.1,
                       np.array([0.6, 0.2, 0.2]), 0.9, False)  # fmt: skip


def _tracks(details, sec=7, nanosec=250_000_000):
    m = track_array()
    C.fill_track_details(m, details, track)
    m.header.stamp.sec, m.header.stamp.nanosec = sec, nanosec
    return m


def _predict(details, **kw):
    out = predicted_array()
    predictions_for(_tracks(details, **kw), out, C.ns_predicted_object)
    return out


def test_predicted_object_msg_roundtrip():
    out = _predict([_detail(1), _detail(2, v=0.0, cls=ObjectClass.PEDESTRIAN)])
    preds = C.predictions_from_msg(out)
    assert [p.track_id for p in preds] == [1, 2]
    for p, o in zip(preds, out.objects):
        assert (
            len(o.x) == len(o.y) == len(o.psi) == len(o.radius) == 31 * len(p.hypotheses) == 31 * len(o.prob)
        )
        assert sum(h.prob for h in p.hypotheses) == np.float32(1.0) or abs(sum(o.prob) - 1.0) < 1e-5
        assert all(len(h.x) == 31 for h in p.hypotheses)
    assert preds[0].size == (4.5, 2.0, 1.5)


def test_stamp_is_track_time():
    out = _predict([_detail()], sec=7, nanosec=250_000_000)
    assert (out.header.stamp.sec, out.header.stamp.nanosec) == (7, 250_000_000)
    assert out.header.frame_id == "map"


def test_node_runs_without_lane_graph():
    out = _predict([_detail()])
    o = out.objects[0]
    assert len(o.prob) >= 1 and np.isfinite(o.x).all()
    assert math.isclose(o.x[0], 1.0, abs_tol=1e-4) and o.x[-1] > o.x[0]  # drives forward along +x


def test_markers_one_line_per_hypothesis():
    out = _predict([_detail(1), _detail(2, v=0.0, cls=ObjectClass.PEDESTRIAN)])
    ms = C.prediction_markers(out, C.ns_marker)
    lines = [k for k in ms if k.type == 4]
    assert len(lines) == sum(len(o.prob) for o in out.objects)
    assert all(len(k.points) == 31 for k in lines)
    wide = max(lines, key=lambda k: k.scale.x)
    assert wide.scale.x > min(k.scale.x for k in lines) or len(lines) == 1
    assert ms[0].action == 3
