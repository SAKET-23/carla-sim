from pathlib import Path

import numpy as np

from hybrid_av.perception.base import Box3D
from hybrid_av.perception.votes import VOTE_CLASSES, vote_posterior
from hybrid_av.tracking.tracker import Tracker, TrackerConfig
from hybrid_av.types import ObjectClass
from tests.tracking.synth import box_obs, ego_at, make_target

EGO = ego_at(0.0)
NAN = np.nan
MEDIA = Path("runs/videos/x5_a9")


def _box(cls, score, x=10.0):
    return Box3D(x, 0.0, 0.8, 4.0, 1.8, 1.6, 0.0, cls, score)


def _step(tr, k, boxes, votes=None):
    t = k * 0.05
    tr.predict(t)
    tr.update_boxes(t, boxes, ego_at(0.0), votes)


def test_class_gate_blocks_pedestrian_box_on_vehicle_track():
    for filt in ("cv", "imm"):
        tr = Tracker(TrackerConfig(filter=filt), [])
        _step(tr, 0, [_box(ObjectClass.CAR, 0.9)], [np.array([1.0, 0.0, 0.0])])
        for k in range(1, 6):  # vehicle votes drive the pedestrian posterior below vote_gate_min
            _step(tr, k, [_box(ObjectClass.CAR, 0.9)], [np.array([1.0, 0.0, NAN])])
        assert tr._tracks[0].post[VOTE_CLASSES.index(ObjectClass.PEDESTRIAN)] < 0.05
        n = len(tr._tracks)
        _step(tr, 6, [_box(ObjectClass.PEDESTRIAN, 0.9)], [np.array([0.0, 1.0, NAN])])
        assert len(tr._tracks) == n + 1 and tr._tracks[0].misses >= 1  # new track, old one not matched


def test_camera_vote_births_low_score_box():
    for filt in ("cv", "imm"):
        tr = Tracker(TrackerConfig(filter=filt), [])
        _step(tr, 0, [_box(ObjectClass.PEDESTRIAN, 0.3)], [np.array([0.0, 0.8, NAN])])
        assert len(tr.tracks(confirmed_only=False)) == 1


def test_no_votes_low_score_no_birth():
    for filt in ("cv", "imm"):
        tr = Tracker(TrackerConfig(filter=filt), [])
        _step(tr, 0, [_box(ObjectClass.PEDESTRIAN, 0.3)])
        assert tr.tracks(confirmed_only=False) == []


def test_votes_none_matches_legacy():
    for filt in ("cv", "imm"):
        out = []
        for votes_on in (False, True):
            rng, tr = np.random.default_rng(3), Tracker(TrackerConfig(filter=filt), [])
            g = make_target(15, 2, -1.0, 0.0)
            for k in range(40):
                t = k * 0.05
                b = box_obs(g, t, ego_at(0.0), 0.3, rng)
                tr.predict(t)
                tr.update_boxes(
                    t, [b], ego_at(0.0), [np.full(3, NAN)] if votes_on else None
                )  # NaN = no evidence
            out.append([(o.id, o.cls, o.x, o.y, o.vx, o.vy, o.yaw) for o in tr.tracks(confirmed_only=False)])
        assert out[0] == out[1] and out[0]


def test_vote_effect_numbers():
    """Group accuracy of the posterior from noisy votes, and low-score pedestrian recall with camera births."""
    rng = np.random.default_rng(0)
    right, n = 0, 400
    for i in range(n):
        person = i % 2 == 0
        p = np.full(4, 0.25)
        for _ in range(5):
            v = np.clip(rng.normal(0.7 if person else 0.3, 0.25), 0, 1)  # noisy person vote
            p = vote_posterior(p, np.array([1 - v, v, NAN]), 0.2, 0.02)
        right += (p[2] + p[3] > 0.5) == person
    acc = right / n
    born = {}
    for votes_on in (False, True):
        c = 0
        for s in range(100):
            tr = Tracker(TrackerConfig(filter="imm"), [])
            v = [np.array([0.0, np.clip(rng.normal(0.7, 0.2), 0, 1), NAN])] if votes_on else None
            _step(tr, 0, [_box(ObjectClass.PEDESTRIAN, 0.3)], v)
            c += len(tr.tracks(confirmed_only=False))
        born[votes_on] = c / 100
    MEDIA.mkdir(parents=True, exist_ok=True)
    (MEDIA / "numbers.txt").write_text(f"group_accuracy {acc:.3f}\nlow_score_ped_birth {born}\n")
    assert acc > 0.9 and born[False] == 0.0 and born[True] > 0.5
