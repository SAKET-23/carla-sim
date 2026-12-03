import dataclasses
import logging

import numpy as np

from hybrid_av.mpc.constraints import spec_rows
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
