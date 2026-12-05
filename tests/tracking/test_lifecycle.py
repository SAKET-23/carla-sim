import dataclasses
import itertools

import numpy as np
import pytest

from hybrid_av.eval.synthetic_targets import FRONT, make_scenario
from hybrid_av.perception.base import Box3D
from hybrid_av.tracking.association import assign_two_stage
from hybrid_av.tracking.tracker import Tracker, TrackerConfig
from hybrid_av.types import EgoState, ObjectClass
from tests.tracking.synth import box_obs, ego_at, make_target, radar_obs

EGO = EgoState(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
IMM = TrackerConfig(filter="imm")


def _car(x, y=0.0, score=1.0):
    return Box3D(x, y, 0.8, 4.5, 1.8, 1.6, 0.0, ObjectClass.CAR, score)


def _step(tr, k, boxes, dt=0.05):
    tr.predict(k * dt)
    tr.update_boxes(k * dt, boxes, EGO)


def _confirmed(n=10, x=20.0):
    tr = Tracker(IMM, [FRONT])
    for k in range(n):
        _step(tr, k, [_car(x)])
    return tr


def test_assign_two_stage_basic():
    hi = np.array([[0.1, 99.0], [99.0, 99.0]])
    lo = np.array([[99.0], [0.5]])
    assert assign_two_stage(hi, lo, 9.0, 4.0) == ([(0, 0)], [(1, 0)], [])


def test_two_stage_keeps_track_on_low_score():
    tr = _confirmed()
    (tid,) = [o.id for o in tr.tracks()]
    for k in range(10, 20):
        _step(tr, k, [_car(20.0, score=0.3)])
    assert [o.id for o in tr.tracks()] == [tid]
    assert not tr.track_details()[0].coasting


def test_low_score_never_births():
    tr = Tracker(IMM, [FRONT])
    for k in range(20):
        _step(tr, k, [_car(20.0, score=0.3)])
    assert tr.tracks(confirmed_only=False) == []


def test_id_recovered_after_occlusion():
    sc = make_scenario("occlusion", 0)
    tr = Tracker(IMM, [FRONT])
    ids = []
    for i, t in enumerate(sc.t):
        tr.predict(t)
        tr.update_boxes(t, sc.boxes[i], sc.ego[i])
        ids.append([o.id for o in tr.tracks(confirmed_only=False)])
    assert ids[39] == [1]
    assert ids[60] == [1]  # same ID right after the gap
    assert [o.id for o in tr.tracks()] == [1]  # reconfirmed
    assert 2 not in {i for row in ids for i in row}


def test_recovered_track_starts_tentative():
    tr = _confirmed()
    k = 10
    for _ in range(40):  # 2 s without boxes: coasted out, now on the lost list
        _step(tr, k, [])
        k += 1
    assert tr.tracks(confirmed_only=False) == []
    _step(tr, k, [_car(20.0)])
    assert tr.tracks() == []  # tentative
    (o,) = tr.tracks(confirmed_only=False)
    assert o.id == 1


def test_duplicate_birth_suppressed():
    tr = Tracker(IMM, [FRONT])
    _step(tr, 0, [_car(20.0), _car(20.5)])
    assert len(tr.tracks(confirmed_only=False)) == 1


def test_coasting_flag_and_score_decay():
    tr = _confirmed()
    scores = [tr.track_details()[0].score]
    for k in range(10, 25):
        _step(tr, k, [])
        (d,) = tr.track_details()
        assert d.coasting
        scores.append(d.score)
    assert all(b < a for a, b in itertools.pairwise(scores))


def test_pedestrian_coasts_shorter():
    tr = Tracker(IMM, [FRONT])
    ped = Box3D(10.0, 0.0, 0.9, 0.6, 0.6, 1.8, 0.0, ObjectClass.PEDESTRIAN, 1.0)
    for k in range(10):
        _step(tr, k, [ped])
    for k in range(10, 10 + 11):  # 0.55 s > coast_s_pedestrian 0.5
        _step(tr, k, [])
    assert tr.tracks(confirmed_only=False) == []


@pytest.mark.parametrize("filt", ["cv", "imm"])
def test_crossing_targets_keep_ids(filt):
    a, b = make_target(20, -6, 0, 3.0), make_target(20, 6, 0, -3.0)
    tr = Tracker(TrackerConfig(filter=filt), [FRONT])
    rng = np.random.default_rng(1)
    early = None
    for k in range(80):
        t = k * 0.05
        e = ego_at(t)
        tr.predict(t)
        tr.update_boxes(t, [box_obs(a, t, e, 0.1, rng), box_obs(b, t, e, 0.1, rng)], e)
        tr.update_radar(t, [d for g in (a, b) if (d := radar_obs(g, t, e, FRONT, 0.1, rng))], e)
        if k == 20:
            early = {round(tk.y): tk.id for tk in tr.tracks()}
    late = {tk.id: tk.y for tk in tr.tracks()}
    assert late[early[-3]] > 3 and late[early[3]] < -3


def test_cv_lifecycle_unchanged():
    cfg = TrackerConfig()
    assert dataclasses.replace(cfg).filter == "cv"
    tr = Tracker(cfg, [FRONT])
    for k in range(10):
        _step(tr, k, [_car(20.0)])
    assert len(tr.tracks()) == 1
    for k in range(10, 14):
        _step(tr, k, [])
    assert len(tr.tracks()) == 1  # 4 misses
    _step(tr, 14, [])
    assert tr.tracks() == []  # 5th miss deletes


def test_track_details_expose_per_model_states():
    tr = _confirmed()
    (d,) = tr.track_details()
    assert d.xm.shape == (3, 7) and d.Pm.shape == (3, 7, 7)
    np.testing.assert_allclose(d.xm, tr._tracks[0].imm.x)
    np.testing.assert_allclose(d.Pm, tr._tracks[0].imm.P)
