import math
from dataclasses import fields

import numpy as np
import pytest

from hybrid_av.eval.synthetic_targets import FRONT, make_scenario
from hybrid_av.perception.base import Box3D
from hybrid_av.tracking.tracker import Tracker, TrackerConfig
from hybrid_av.types import EgoState, ObjectClass, ObjectState
from tests.tracking import make_cv_reference, make_imm_reference

EGO = EgoState(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


def test_filter_cv_is_unchanged():
    d = np.load(make_cv_reference.PATH)
    for key, radar_on in (("cv_radar_off", False), ("cv_radar_on", True)):
        np.testing.assert_allclose(make_cv_reference.replay(d, radar_on), d[key], rtol=0, atol=1e-12)


def _run_stb(seed, filt):
    sc = make_scenario("straight_turn_brake", seed)
    tr = Tracker(TrackerConfig(filter=filt), [FRONT])
    err = {"turn": [], "brake": []}
    for i, t in enumerate(sc.t):
        tr.predict(t)
        tr.update_boxes(t, sc.boxes[i], sc.ego[i])
        trk = tr.tracks()
        if trk and t >= 4.0:
            g = sc.gt[i][0]
            e = math.hypot(trk[0].vx, trk[0].vy) - math.hypot(g.vx, g.vy)
            err["turn" if t < 8.0 else "brake"].append(e)
    return {k: float(np.sqrt(np.mean(np.square(v)))) for k, v in err.items()}


@pytest.mark.parametrize("seg", ["turn", "brake"])
def test_imm_beats_cv_turn(seg):
    imm = np.mean([_run_stb(s, "imm")[seg] for s in range(20)])
    cv = np.mean([_run_stb(s, "cv")[seg] for s in range(20)])
    assert imm < cv


def _drive(tr, boxes_per_scan, dt=0.05):
    for k, b in enumerate(boxes_per_scan):
        tr.predict(k * dt)
        tr.update_boxes(k * dt, [b], EGO)
    return tr


def test_pedestrian_uses_cv():
    tr = Tracker(TrackerConfig(filter="imm"), [FRONT])
    boxes = [
        Box3D(10 + 1.2 * 0.05 * k, 3 + 0.5 * 0.05 * k, 0.9, 0.6, 0.6, 1.8, 0.0, ObjectClass.PEDESTRIAN, 1.0)
        for k in range(40)
    ]
    _drive(tr, boxes)
    (d,) = tr.track_details()
    np.testing.assert_array_equal(d.mu, [1, 0, 0])
    assert d.obj.yaw == math.atan2(d.obj.vy, d.obj.vx)


def _parked(yaws, x=20.0):
    tr = Tracker(TrackerConfig(filter="imm"), [FRONT])
    boxes = [Box3D(x, 0.0, 0.8, 4.5, 1.8, 1.6, y, ObjectClass.CAR, 1.0) for y in yaws]
    return _drive(tr, boxes)


def test_stationary_heading_frozen():
    rng = np.random.default_rng(0)
    true = 0.4
    tr = Tracker(TrackerConfig(filter="imm"), [FRONT])
    for k in range(100):
        b = Box3D(20.0, 0.0, 0.8, 4.5, 1.8, 1.6, true + rng.uniform(-0.17, 0.17), ObjectClass.CAR, 1.0)
        tr.predict(k * 0.05)
        tr.update_boxes(k * 0.05, [b], EGO)
        for o in tr.tracks():
            assert o.yaw_rate == 0.0
            assert abs(o.yaw - true) < math.radians(10)


def test_heading_flip_rejected_at_low_speed():
    tr = Tracker(TrackerConfig(filter="imm"), [FRONT])
    dt, v = 0.05, 0.8
    for k in range(60):
        yaw = 0.0 if k < 40 else math.radians(170)
        b = Box3D(20 + v * dt * k, 0.0, 0.8, 4.5, 1.8, 1.6, yaw, ObjectClass.CAR, 1.0)
        tr.predict(k * dt)
        tr.update_boxes(k * dt, [b], EGO)
        if k == 39:
            before = tr.tracks()[0].yaw
    assert abs(math.remainder(tr.tracks()[0].yaw - before, 2 * math.pi)) < math.radians(20)


def test_track_details_consistent_with_tracks():
    sc = make_scenario("crossing", 3)
    tr = Tracker(TrackerConfig(filter="imm"), [FRONT])
    for i, t in enumerate(sc.t[:80]):
        tr.predict(t)
        tr.update_boxes(t, sc.boxes[i], sc.ego[i])
    objs, dets = tr.tracks(), tr.track_details()
    assert objs and len(objs) == len(dets)
    for o, d in zip(objs, dets):
        for f in fields(ObjectState):
            np.testing.assert_array_equal(getattr(d.obj, f.name), getattr(o, f.name))
        np.testing.assert_allclose(d.P, d.P.T, atol=1e-12)
        assert d.x.shape == (7,) and d.mu.shape == (3,)


def test_objectstate_defaults_unchanged():
    o = ObjectState(1, ObjectClass.CAR, 0, 0, 0, 0, 4, 2, 1.5, 0, 0)
    assert o.yaw_rate == 0.0 and o.ax == 0.0


@pytest.mark.parametrize("box_yaw", [0.0, math.pi])
def test_reversed_box_yaw_one_track(box_yaw):
    tr = Tracker(TrackerConfig(filter="imm"), [FRONT])
    ids = set()
    for k in range(80):
        b = Box3D(60 - 10 * 0.05 * k, 0.0, 0.8, 4.5, 1.8, 1.6, box_yaw, ObjectClass.CAR, 1.0)
        tr.predict(k * 0.05)
        tr.update_boxes(k * 0.05, [b], EGO)
        ids |= {o.id for o in tr.tracks(confirmed_only=False)}
    (o,) = tr.tracks()
    assert len(ids) == 1
    assert math.hypot(o.vx, o.vy) == pytest.approx(10.0, abs=1.0) and o.vx < 0
    assert abs(math.remainder(o.yaw - math.pi, 2 * math.pi)) < 0.3


def test_gate_outlier_box_does_not_birth_duplicate():
    # a true box just outside its own track's gate (1% of boxes) must not start a second track
    tr = Tracker(TrackerConfig(filter="imm"), [FRONT])
    for k in range(60):
        dx = 1.2 if k == 59 else 0.0
        b = Box3D(20.0 + dx, 0.0, 0.8, 4.5, 1.8, 1.6, 0.0, ObjectClass.CAR, 1.0)
        tr.predict(k * 0.05)
        tr.update_boxes(k * 0.05, [b], EGO)
    assert len(tr.tracks(confirmed_only=False)) == 1


def test_imm_results_unchanged_by_speed_work():
    ref = np.load(make_imm_reference.PATH)["rows"]
    np.testing.assert_allclose(make_imm_reference.replay(), ref, rtol=0, atol=1e-9)


def test_coasting_track_does_not_take_new_car_2m_away():
    tr = Tracker(TrackerConfig(filter="imm"), [FRONT])
    for k in range(70):
        tr.predict(k * 0.05)
        if k < 40:
            boxes = [Box3D(20.0, 0.0, 0.8, 4.5, 1.8, 1.6, 0.0, ObjectClass.CAR, 1.0)]
        elif k < 46:  # 0.3 s dropout
            boxes = []
        else:  # a different car appears 2 m away
            boxes = [Box3D(22.0, 0.0, 0.8, 4.5, 1.8, 1.6, 0.0, ObjectClass.CAR, 1.0)]
        tr.update_boxes(k * 0.05, boxes, EGO)
        if k == 48:  # 0.2 s after the new car appeared: a new, confirmed ID
            assert [o.id for o in tr.tracks() if abs(o.x - 22.0) < 0.5] not in ([], [1])


def test_tentative_clutter_track_does_not_steal_a_confirmed_tracks_box():
    # a clutter box (score 0.9) 1.5 m beside a confirmed track births a tentative track; the next true boxes are
    # closer to it than to the confirmed track, but the confirmed track is matched first, so no twin confirms
    tr = Tracker(TrackerConfig(filter="imm"), [FRONT])
    car = lambda x, s=1.0: Box3D(x, 0.0, 0.8, 4.5, 1.8, 1.6, 0.0, ObjectClass.CAR, s)
    for k in range(60):
        boxes = [car(20.0)]
        if k == 30:
            boxes.append(car(21.5, 0.9))
        elif k > 30:
            boxes = [car(20.9)]
        tr.predict(k * 0.05)
        tr.update_boxes(k * 0.05, boxes, EGO)
        if 31 <= k < 45:
            assert [o.id for o in tr.tracks()] == [1], k


def test_track_detail_age_is_time_since_birth():
    tr = Tracker(TrackerConfig(filter="imm"), [FRONT])
    boxes = [Box3D(20 + 10 * 0.05 * k, 0.0, 0.8, 4.5, 1.8, 1.6, 0.0, ObjectClass.CAR, 1.0) for k in range(20)]
    _drive(tr, boxes)
    (d,) = tr.track_details()
    assert d.age_s == pytest.approx(19 * 0.05)
