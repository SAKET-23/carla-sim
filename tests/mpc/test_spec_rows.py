import dataclasses
import json
from pathlib import Path

import numpy as np

from hybrid_av.mpc.constraints import spec_rows, specs_from_reference
from hybrid_av.mpc.controller import BicycleMPC, MPCConfig
from hybrid_av.types import ConstraintSpec, EgoState, ObjectClass, ObjectState
from hybrid_av.vehicle.params import VehicleParams
from tests.mpc.helpers import circle_reference, straight_reference
from tests.mpc.legacy_qp_cases import capture, legacy_cases, qp_hash

P, CFG = VehicleParams(), MPCConfig()
SPEC = dataclasses.replace(CFG, obstacle_rows="spec")
N, DT = CFG.N, CFG.dt
T_NODES = (np.arange(N) + 1) * DT  # ego.t = 0
EGO = EgoState(0.0, 0.0, 0.0, 0.0, 6.0, 0.0, 0.0)


def _car(i, x, y, yaw, vx, vy, length=4.7, width=1.9):
    return ObjectState(i, ObjectClass.CAR, x, y, 0.0, yaw, length, width, 1.5, vx, vy)


def _rows(specs, ref, objs):
    return spec_rows(specs, ref, objs, T_NODES[0], T_NODES, P.length, P.width, SPEC)


def test_config_defaults_legacy():
    assert CFG.obstacle_rows == "legacy" and CFG.max_obstacles == 4
    assert (CFG.w_slack_corridor, CFG.use_corridor, CFG.cbf_gamma, CFG.terminal_stop) == (
        1e4,
        False,
        0.0,
        False,
    )
    assert (CFG.a_comfort, CFG.spec_prob_min, CFG.yield_slack_brake) == (3.0, 0.15, 0.3)


def test_yield_row_independent_of_warm_start():
    car = _car(1, 14.0, -6.0, np.pi / 2, 0.0, 8.0)
    mpc, rows = BicycleMPC(P, SPEC), []
    orig = mpc.qp.build
    mpc.qp.build = lambda *a, **k: (rows.append(np.array(a[7])), orig(*a, **k))[1]
    ref = straight_reference(EGO, 6.0)
    mpc.solve(EGO, ref, 1.0, obstacles=[car])
    mpc._plan_x = mpc._plan_x.copy()
    mpc._plan_x[:, 4] += 1.0  # the previous plan moves sideways by 1 m
    mpc.solve(EGO, ref, 1.0, obstacles=[car])
    assert np.any(rows[0][:, 0, :2]) and np.array_equal(rows[0], rows[1])


def test_yield_row_has_zero_lateral_coefficient_in_a_curve():
    ref = circle_reference(EGO, 12.0, 6.0)
    H = _rows([ConstraintSpec(1, 0, "yield", float(ref.s[0]) + 8.0, 0.0, 10.0)], ref, [])
    n = np.column_stack([-np.sin(ref.psi[1:]), np.cos(ref.psi[1:])])
    assert np.all(np.abs(np.sum(n * H[:, 0, :2], axis=1)) < 1e-12)
    assert np.all(np.hypot(H[:, 0, 0], H[:, 0, 1]) > 0.99)


def test_keep_left_side_fixed_while_object_crosses_reference():
    ref = straight_reference(EGO, 6.0)
    car = _car(1, 12.0, -3.0, np.pi / 2, 0.0, 6.0)  # crosses y = 0 within the horizon
    H = _rows([ConstraintSpec(1, 0, "keep_left", 0.0, 0.0, 10.0)], ref, [car])
    assert np.allclose(H[:, 0, :2], [0.0, -1.0])  # n . p >= ..., n = left normal, every row
    assert np.all(np.diff(H[:, 0, 2]) < 0)  # the bound follows the object's lateral position


def test_specs_from_reference_crossing_car_is_yield():
    ref = straight_reference(EGO, 6.0)
    sp = specs_from_reference(
        ref, [_car(1, 15.0, -8.0, np.pi / 2, 0.0, 8.0)], T_NODES, CFG, P.length, P.width
    )
    assert [s.kind for s in sp] == ["yield"] and sp[0].track_id == 1
    assert 8.0 < sp[0].s_a < 13.5 and sp[0].t_from == 0.0 and 0.0 < sp[0].t_to <= (N - 1) * DT


def test_specs_from_reference_adjacent_parked_car_is_keep():
    ref = straight_reference(EGO, 6.0)
    left = specs_from_reference(ref, [_car(1, 4.0, 3.5, 0.0, 0.0, 0.0)], T_NODES, CFG, P.length, P.width)
    right = specs_from_reference(ref, [_car(2, 4.0, -3.5, 0.0, 0.0, 0.0)], T_NODES, CFG, P.length, P.width)
    assert [s.kind for s in left] == ["keep_right"] and [s.kind for s in right] == ["keep_left"]


def test_unused_rows_are_neutral():
    ref = straight_reference(EGO, 6.0)
    assert _rows([], ref, []).shape == (N, 4, 3)
    H = _rows([ConstraintSpec(1, 0, "yield", 20.0, 0.0, 0.5)], ref, [])
    assert (
        H.shape == (N, 4, 3) and np.all(H[:, 1:] == [0.0, 0.0, 1.0]) and np.all(H[11:, 0] == [0.0, 0.0, 1.0])
    )


def test_spec_outside_horizon_gets_no_row():
    ref = straight_reference(EGO, 6.0)
    late = _car(1, 15.0, -40.0, np.pi / 2, 0.0, 8.0)  # reaches the path after 5 s
    assert specs_from_reference(ref, [late], T_NODES, CFG, P.length, P.width) == []
    H = _rows([ConstraintSpec(1, 0, "yield", 20.0, 5.0, 6.0)], ref, [late])
    assert np.all(H == [0.0, 0.0, 1.0])


def test_legacy_qp_bit_identical():
    ref = json.loads((Path(__file__).parents[1] / "fixtures" / "mpc_legacy_qp_hashes.json").read_text())
    cases = legacy_cases()
    assert len(cases) == len(ref) == 20
    for case, want in zip(cases, ref):
        P_, A, q, l, u, ctl = capture(case)
        assert qp_hash(P_, A, q, l, u) == want["hash"]
        assert np.allclose(ctl, want["control"], atol=1e-6)


def test_distant_object_gets_no_keep_spec_and_no_steering_row():
    ref = straight_reference(EGO, 6.0)  # 6 m of reference
    for x in (30.0, 45.0, 60.0):
        car = _car(1, x, 3.5, 0.0, 0.0, 0.0)  # beside the lane, but far past the end of the reference
        assert specs_from_reference(ref, [car], T_NODES, CFG, P.length, P.width) == []
        assert np.all(
            _rows(specs_from_reference(ref, [car], T_NODES, CFG, P.length, P.width), ref, [car]) == [0, 0, 1]
        )


def test_lead_car_beyond_a_bend_gets_no_phantom_yield():
    ref = circle_reference(
        EGO, 12.0, 6.0
    )  # ends heading ~ +14 deg; the tangent extension misses a car round the bend
    th = np.arctan2(ref.x[-1], 12.0 - ref.y[-1])
    for d in (40.0, 54.0):
        car = _car(
            1, ref.x[-1] + d * np.cos(th), ref.y[-1] + d * np.sin(th), th, 0.0, 0.0
        )  # on the tangent line
        assert specs_from_reference(ref, [car], T_NODES, CFG, P.length, P.width) == []
