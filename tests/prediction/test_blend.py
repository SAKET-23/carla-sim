import dataclasses

import numpy as np
import pytest

from hybrid_av.prediction.blend import PredictionConfig, blend, predict_object, predict_objects
from hybrid_av.prediction.pedestrian import PedestrianConfig
from hybrid_av.prediction.physics import rollout_physics
from hybrid_av.types import Hypothesis, ObjectClass, ObjectState, TrackDetail

from .stub_graph import line, stub_graph_from_polylines
from .test_lane_aligned import car, fork_graph, two_lanes


def hyp(prob, x, y, psi, r):
    return Hypothesis(
        prob, np.full(31, x, float), np.full(31, y, float), np.full(31, psi, float), np.full(31, r, float)
    )


def test_weight_ramp():
    phys, lane = hyp(1.0, 0, 0, 0, 2.0), hyp(0.7, 10, 5, 0, 1.0)
    (b,) = blend(phys, [lane], t_blend=1.5)
    assert (b.x[0], b.y[0], b.radius[0]) == (0.0, 0.0, 2.0)  # w(0) = 1: physics
    assert (b.x[15], b.y[15], b.radius[15]) == pytest.approx((10, 5, 1.0))  # w(1.5) = 0: lane
    assert (b.x[30], b.y[30]) == (10, 5) and b.x[5] == pytest.approx(10 * (1 - (1 - 5 / 15)))
    assert b.prob == pytest.approx(0.7)


def test_heading_blend_wraps():
    phys, lane = hyp(1.0, 0, 0, np.radians(179), 1.0), hyp(1.0, 0, 0, np.radians(-179), 1.0)
    (b,) = blend(phys, [lane], t_blend=1.5)
    assert abs(np.cos(b.psi[7]) + 1) < 1e-3 and abs(np.sin(b.psi[7])) < 0.05  # near 180, not near 0


def test_blend_without_lanes_is_physics():
    phys = hyp(1.0, 1, 2, 0.3, 1.0)
    assert blend(phys, []) == (phys,)


def test_no_graph_gives_physics_only():
    d = car(v=10.0)
    po = predict_object(d, None, PredictionConfig())
    assert len(po.hypotheses) == 1 and po.hypotheses[0].prob == 1.0
    ref = rollout_physics(d, PredictionConfig().physics)
    np.testing.assert_allclose(po.hypotheses[0].x, ref.x)
    assert (po.track_id, po.cls, po.size) == (1, ObjectClass.CAR, (4.5, 1.8, 1.5))


def test_max_three_hypotheses_normalised():
    po = predict_object(car(x=-20.0, y=0.2, vlat=0.5), fork_graph(), PredictionConfig())
    assert 2 <= len(po.hypotheses) <= 3
    assert sum(h.prob for h in po.hypotheses) == pytest.approx(1.0)
    po = predict_object(car(y=0.9, vlat=1.2), two_lanes(True), PredictionConfig())
    assert len(po.hypotheses) <= 3 and sum(h.prob for h in po.hypotheses) == pytest.approx(1.0)


def test_pedestrian_dispatch_uses_road_edge():
    obj = ObjectState(2, ObjectClass.PEDESTRIAN, 20.0, -3.0, 0.0, 0.0, 0.5, 0.5, 1.7, 0.0, 0.0)
    d = TrackDetail(obj, np.zeros(7), np.eye(7) * 0.1, np.array([1.0, 0, 0]), 0.9, False)
    g = stub_graph_from_polylines([line(0, 0, 100, 0)])
    po = predict_object(
        d, g, PredictionConfig(pedestrian=PedestrianConfig(cross_speed=1.4, cross_angle=np.pi / 4))
    )
    assert len(po.hypotheses) == 3  # waiting at the kerb: continue, stop, cross
    cross = po.hypotheses[2]
    assert cross.y[-1] > -3.0 + 3.0 and cross.x[-1] == pytest.approx(20.0, abs=0.1)
    assert len(predict_object(d, None, PredictionConfig()).hypotheses) == 2


@pytest.mark.parametrize("graph", [None, "lanes"])
def test_batched_predict_equals_per_object_on_20_objects(graph):
    """F10: the batched tick gives the per-object outputs to 1e-9 (cars, pedestrians, every IMM model, a stopped car)."""
    g = None if graph is None else two_lanes(True)
    rng = np.random.default_rng(3)
    dets = []
    for i in range(20):
        d = car(x=float(rng.uniform(0, 40)), y=3.5 * (i % 2), v=0.1 if i == 7 else float(rng.uniform(3, 15)))
        x = d.x.copy()
        x[5], x[6] = rng.normal(0, 0.3), rng.normal(0, 1.5)
        cls = ObjectClass.PEDESTRIAN if i % 5 == 4 else ObjectClass.CAR
        dets.append(dataclasses.replace(d, x=x, mu=np.eye(3)[i % 3], obj=dataclasses.replace(d.obj, cls=cls)))
    cfg = PredictionConfig()
    got, want = predict_objects(dets, g, cfg), [predict_object(d, g, cfg) for d in dets]
    assert len(got) == 20
    for a, b in zip(got, want):
        assert (a.track_id, a.cls, a.size, len(a.hypotheses)) == (
            b.track_id,
            b.cls,
            b.size,
            len(b.hypotheses),
        )
        for ha, hb in zip(a.hypotheses, b.hypotheses):
            for f in ("prob", "x", "y", "psi", "radius", "radius_across"):
                if getattr(hb, f) is not None:
                    np.testing.assert_allclose(getattr(ha, f), getattr(hb, f), atol=1e-9, rtol=0)


def test_no_graph_with_model_states_gives_model_hypotheses():
    from .test_physics import models_detail

    po = predict_object(models_detail(), None, PredictionConfig())
    assert len(po.hypotheses) == 3 and sum(h.prob for h in po.hypotheses) == pytest.approx(1.0)
    assert po.hypotheses[0].prob == pytest.approx(0.5)
