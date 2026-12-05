import dataclasses
import logging

import numpy as np

from hybrid_av.mpc.constraints import select_specs, spec_rows
from hybrid_av.mpc.controller import MPCConfig
from hybrid_av.mpc.corridor import resample_predictions
from hybrid_av.types import ConstraintSpec, EgoState, Hypothesis, ObjectClass, ObjectState, PredictedObject
from hybrid_av.vehicle.params import VehicleParams
from tests.mpc.helpers import straight_reference

P = VehicleParams()
CFG = dataclasses.replace(MPCConfig(), obstacle_rows="spec", max_obstacles=2)
N, DT = CFG.N, CFG.dt
NODES = np.arange(N + 1) * DT
EGO = EgoState(0.0, 0.0, 0.0, 0.0, 6.0, 0.0, 0.0)
REF = straight_reference(EGO, 6.0)


def _car(i, x, y):
    return ObjectState(i, ObjectClass.CAR, x, y, 0.0, 0.0, 4.5, 1.9, 1.5, 0.0, 0.0)


def _rows(specs, objs=(), preds=()):
    return spec_rows(specs, REF, objs, NODES[1], NODES[1:], P.length, P.width, CFG, preds)


def _pred(i, x, y, prob=1.0):
    h = Hypothesis(prob, np.full(31, x), np.full(31, y), np.zeros(31), np.zeros(31))
    return PredictedObject(i, ObjectClass.CAR, (4.5, 1.9, 1.5), (h,))


def _keep(i, kind="keep_left", h=0):
    return ConstraintSpec(i, h, kind, 0.0, 0.0, 1.0)


def test_slot_ranking_by_clearance_not_distance():
    # D is nearest the ego but far from the reference; E is nearest the reference; J = 2
    objs = [_car(1, -3.8, 0.3), _car(2, 6.0, 3.0), _car(3, 2.0, -3.5)]
    specs = [_keep(1), _keep(2), _keep(3)]
    H = _rows(specs, objs)
    D = 0.95 + 0.5 * P.width + CFG.obstacle_margin
    assert np.allclose(
        H[0, :, 2], [-(3.0 + D), -(-3.5 + D)]
    )  # slot 0 = car 2, slot 1 = car 3; car 1 has none


def test_more_specs_than_slots_keeps_smallest_clearance_and_logs_drop(caplog):
    objs = [_car(1, 6.0, 12.0), _car(2, 6.0, 6.0), _car(3, 6.0, 3.0)]
    with caplog.at_level(logging.INFO, logger="hybrid_av.mpc.constraints"):
        H = _rows([_keep(1), _keep(2), _keep(3)], objs)
    D = 0.95 + 0.5 * P.width + CFG.obstacle_margin
    assert "dropped 1 of 3" in caplog.text
    assert np.allclose(H[0, :, 2], [-(6.0 + D), -(3.0 + D)])  # given order, car 1 dropped


def test_hypothesis_below_spec_prob_min_gets_no_slot():
    objs = [_car(1, 6.0, 3.0)]
    preds = resample_predictions([_pred(1, 6.0, 3.0, prob=0.10)], NODES[0], NODES)
    assert not np.any(_rows([_keep(1)], objs, preds)[:, :, :2])
    preds = resample_predictions([_pred(1, 6.0, 3.0, prob=0.20)], NODES[0], NODES)
    assert np.any(_rows([_keep(1)], objs, preds)[:, 0, :2])


def test_unused_rows_are_neutral_with_8_slots():
    cfg8 = dataclasses.replace(CFG, max_obstacles=8)
    H = spec_rows([_keep(1)], REF, [_car(1, 6.0, 3.0)], NODES[1], NODES[1:], P.length, P.width, cfg8)
    assert H.shape == (N, 8, 3)
    assert np.allclose(H[:, 1:], [0.0, 0.0, 1.0]) and np.any(H[:, 0, :2])


def _yield_slots(specs, objs, preds):
    sel = select_specs(
        specs, REF, preds, CFG.max_obstacles, CFG.spec_prob_min, objs, NODES[1:] - NODES[1], CFG.dt
    )
    return [j for j, sp in enumerate(sel) if sp.kind == "yield"]


def test_yield_slots_follow_dropped_and_ranked_specs():
    y = ConstraintSpec(9, 0, "yield", 5.0, 0.0, 1.0)
    t = np.array([np.cos(REF.psi[1]), np.sin(REF.psi[1])])
    row = [t[0], t[1], t @ np.array([REF.x[1], REF.y[1]]) + 5.0 - REF.s[1]]
    # (a) a keep spec below spec_prob_min before the yield: the yield moves to slot 0
    objs = [_car(1, 6.0, 3.0)]
    preds = resample_predictions([_pred(1, 6.0, 3.0, prob=0.10)], NODES[0], NODES)
    specs = [_keep(1), y]
    slots = _yield_slots(specs, objs, preds)
    assert slots == [0] and np.allclose(_rows(specs, objs, preds)[0, slots[0]], row)
    # (b) the third keep spec (J = 2) is dropped for clearance; the yield (no object: clearance 0) keeps its slot
    objs = [_car(1, 6.0, 12.0), _car(2, 6.0, 9.0)]
    specs = [
        dataclasses.replace(_keep(1), t_from=0.9),
        dataclasses.replace(_keep(2), t_from=0.9),
        y,
    ]  # open after the yield
    slots = _yield_slots(specs, objs, ())
    assert slots == [1] and np.allclose(_rows(specs, objs)[0, slots[0]], row)


def test_dangerous_object_listed_last_among_eight_gets_a_slot():
    """PRD-06 starvation: 7 harmless alongside objects (smallest centre distance) and one true conflict ahead,
    listed last, with 4 slots. Ranking by time-to-conflict puts the yield first; ranking by clearance dropped it."""
    cfg4 = dataclasses.replace(CFG, max_obstacles=4)
    objs = [_car(i, 4.0 + 2.0 * i, 3.5) for i in range(1, 8)] + [_car(8, 25.0, 0.0)]
    keeps = [
        ConstraintSpec(i, 0, "keep_left", 0.0, 0.8, 1.0) for i in range(1, 8)
    ]  # window opens after the yield's time
    specs = keeps + [ConstraintSpec(8, 0, "yield", 3.0, 0.0, 1.0)]
    sel = select_specs(specs, REF, (), 4, cfg4.spec_prob_min, objs, NODES[1:] - NODES[1], cfg4.dt)
    assert 8 in [sp.track_id for sp in sel]
    assert sel[[sp.track_id for sp in sel].index(8)].kind == "yield" and len(sel) == 4
    H = spec_rows(specs, REF, objs, NODES[1], NODES[1:], P.length, P.width, cfg4)
    assert np.any(
        np.isclose(H[:, :, 0], 1.0) & np.isclose(H[:, :, 1], 0.0)
    )  # a yield row (a = along the reference)


def test_keep_spec_active_now_keeps_its_slot_against_far_yields():
    """A keep spec has time-to-conflict t_from, not infinity: a car alongside now must keep its lateral bound while
    four yields further ahead compete for the same 4 slots."""
    objs = [_car(1, 2.0, 3.5)] + [_car(i, 40.0 + 5 * i, 0.0) for i in range(2, 6)]
    specs = [ConstraintSpec(i, 0, "yield", 30.0 + 5 * i, 0.0, 1.0) for i in range(2, 6)] + [_keep(1)]
    sel = select_specs(specs, REF, (), 4, CFG.spec_prob_min, objs, NODES[1:] - NODES[1], CFG.dt)
    assert 1 in [sp.track_id for sp in sel] and len(sel) == 4
