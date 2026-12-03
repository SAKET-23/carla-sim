import dataclasses

import numpy as np

from hybrid_av.mpc.controller import BicycleMPC, MPCConfig
from hybrid_av.mpc.qp import NU, NX, QPBuilder
from hybrid_av.types import ConstraintSpec, EgoState
from hybrid_av.vehicle.params import VehicleParams
from tests.mpc.helpers import straight_reference
from tests.mpc.test_qp import _inputs

P = VehicleParams()
BASE = dataclasses.replace(MPCConfig(), max_obstacles=8, obstacle_rows="spec")
N, J, G = 20, 8, 0.3


def _obstacle_ub(cfg, x0_x):
    A, B, c, x0, ref, u0, fric, _ = _inputs(10.0, 0.0, 0)
    x0 = x0.copy()
    x0[3] = x0_x
    H = np.tile([0.0, 0.0, 1.0], (N, J, 1))
    H[:, 0] = [1.0, 0.0, 10.0]  # x <= 10 at every node, slot 0 only
    qb = QPBuilder(P, cfg)
    _, _, _, _, up = qb.build(A, B, c, x0, ref, u0, fric, H, False)
    r0 = NX + NX * N + NU * N + N + 2 * N
    return up[r0 : r0 + N * J].reshape(N, J)


def test_replace_gamma0_is_bit_identical_to_keep():
    a = _obstacle_ub(dataclasses.replace(BASE, cbf_mode="replace"), 10.5)
    b = _obstacle_ub(BASE, 10.5)
    np.testing.assert_array_equal(a, b)


def test_replace_swaps_plain_rows_for_the_cbf_recovery_bound():
    keep = _obstacle_ub(dataclasses.replace(BASE, cbf_gamma=G), 10.5)
    rep = _obstacle_ub(dataclasses.replace(BASE, cbf_gamma=G, cbf_mode="replace"), 10.5)
    np.testing.assert_array_equal(keep[:, 0], 10.0)  # keep: plain rows untouched
    # node 1: h_1 >= (1 - gamma) h_0 with h_0 = -0.5 -> x_1 <= c + (1 - gamma) * 0.5
    assert rep[0, 0] == np.float64(G * 10.0 + (1 - G) * 10.5)
    assert np.all(np.isinf(rep[1:, 0]))  # later nodes: the chained CBF row only
    np.testing.assert_array_equal(rep[:, 1:], keep[:, 1:])  # unused slots stay neutral


def test_replace_solves_from_an_infeasible_start():
    mpc = BicycleMPC(P, dataclasses.replace(BASE, cbf_gamma=G, cbf_mode="replace"))
    ego = EgoState(0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0)
    spec = ConstraintSpec(1, 0, "yield", -0.5, 0.0, 1.0)  # ego CG 0.5 m past the row
    r = mpc.solve(ego, straight_reference(ego, 2.0), 1.0, specs=[spec])
    assert r.status in ("solved", "solved_inaccurate") and r.control.ax < 0.0


def test_terminal_stop_keeps_steering_locked_and_stops_before_the_parked_car():
    # 70 km/h, reference ignores a parked car 60 m ahead: only the rows can stop it. Steering used to ease the
    # brake below the planned stop (the linearised vy*r term), so the ego stopped inside the car.
    from hybrid_av.types import ObjectClass, ObjectState
    from tests.mpc.swerve_cases import CAR, closed_loop_obs

    car = ObjectState(1, ObjectClass.CAR, 60.0, 0.0, 0.0, 0.0, *CAR, 0.0, 0.0)
    cfg = dataclasses.replace(BASE, use_corridor=True, terminal_stop=True)
    v = 70 / 3.6
    out = closed_loop_obs(
        BicycleMPC(P, cfg),
        lambda e: straight_reference(e, v),
        lambda t: (car,),
        np.array([v, 0, 0, 0, 0, 0]),
        500,
    )
    yield_line = 60.0 - CAR[0] / 2 - P.length / 2 - cfg.obstacle_margin
    assert out["x"][-1, 3] <= yield_line and out["x"][-1, 0] < 0.1
    assert np.abs(out["x"][:, 4]).max() < 0.1  # was 0.85 m
