"""PRD-09 speed-up must not change outputs: 50-object scene (plus a lateral-jitter variant that triggers lane
changes) against the output stored before batching (fixtures/lane_hyp_50.npz)."""

import dataclasses
import importlib.util
import math
from pathlib import Path

import numpy as np

from hybrid_av.prediction.blend import predict_objects
from hybrid_av.types import ObjectClass, ObjectState, TrackDetail

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = Path(__file__).parent / "fixtures/lane_hyp_50.npz"
_SPEC = importlib.util.spec_from_file_location("eval_prediction", ROOT / "scripts/eval_prediction.py")
ep = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(ep)


def _lane_scene(n=50):
    """n cars on a two-lane road with lane changes and a junction at x = 100 (straight on or a left arc)."""
    g = ep.make_graph(
        [
            ep.line(0, 0, 100, 0),
            ep.line(0, 3.5, 100, 3.5),
            ep.line(100, 0, 300, 0),
            ep.arc_from(np.array([100.0, 0.0]), 0.0, 30.0, np.pi / 2),
        ],
        [(0, 1, "left"), (1, 0, "right")],
    )
    rng = np.random.default_rng(2)
    dets = []
    for i in range(n):
        v, lane = rng.uniform(5, 15), i % 2
        psi = rng.normal(0, 0.08)
        o = ObjectState(
            i, ObjectClass.CAR, float(rng.uniform(20, 98)), float(3.5 * lane + rng.uniform(-1.2, 1.2)), 0.8,
            psi, 4.5, 1.8, 1.6, v * math.cos(psi), v * math.sin(psi) + float(rng.uniform(-1.5, 1.5)), 0.0,
            float(rng.uniform(-1, 1)), None, float(rng.normal(0, 0.2)),
        )  # fmt: skip
        x = np.array([o.x, o.y, 0.8, v, psi, o.yaw_rate, 0.0])
        mu = np.eye(3)[i % 3]
        dets.append(TrackDetail(o, x, np.diag([0.1, 0.1, 0.01, 0.1, 0.01, 0.01, 0.1]), mu, 1.0, False))
    return dets, g


def _scenes():
    dets, g = ep.prd09_scene()
    rng = np.random.default_rng(1)
    jit = []
    for d in dets:
        dy, dvy = float(rng.uniform(-1.7, 1.7)), float(rng.uniform(-2.5, 2.5))
        o = dataclasses.replace(d.obj, y=d.obj.y + dy, vy=d.obj.vy + dvy)
        x = d.x.copy()
        x[1] += dy
        jit.append(dataclasses.replace(d, obj=o, x=x))
    return {"plain": (dets, g), "jitter": (jit, g), "lanes": _lane_scene()}


def flatten():
    scenes = _scenes()
    cfg = ep.load_config(ep.CONFIG)
    out = {}
    for name, (dets, g) in scenes.items():
        for po in predict_objects(dets, g, cfg):
            for k, h in enumerate(po.hypotheses):
                out[f"{name}/{po.track_id}/{k}"] = np.concatenate(
                    [
                        [h.prob],
                        h.x,
                        h.y,
                        h.psi,
                        h.radius,
                        np.zeros(0) if h.radius_across is None else h.radius_across,
                    ]
                )
    return out


def test_outputs_match_stored_to_1e_9():
    new, old = flatten(), np.load(FIXTURE)
    assert set(new) == set(old.files)
    multi = [k for k in new if k.startswith("lanes/") and not k.endswith("/0")]
    assert len(multi) >= 10  # lane changes and junction branches are exercised
    for k in new:
        np.testing.assert_allclose(new[k], old[k], rtol=0, atol=1e-9, err_msg=k)
