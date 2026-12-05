import dataclasses

import numpy as np
import pytest

pytest.importorskip("acados_template")

from hybrid_av.mpc.nmpc import BicycleNMPC, NMPCConfig
from hybrid_av.types import EgoState, ObjectClass, ObjectState
from hybrid_av.vehicle.params import TyreParams, VehicleParams
from scripts.compare_controllers import run_cutin_sweep
from tests.mpc.helpers import straight_reference
from tests.mpc.swerve_cases import CAR, crossing_car, decel_reference
from tests.mpc.test_nmpc_constraints import CFG, _fresh, _loop

P, T = VehicleParams(), TyreParams()
# first-tick controls of the A7 NMPC (018390b) on the crossing-car loop below, every 4th tick of 40
A7_AX = [
    -0.5985419999998711, -2.2888507404027494, -2.32099116098625, -2.24946583021042, -2.216083647387317,
    -2.1450491070937434, -2.0913039968835365, -2.0576205552425586, -2.001560479496008, -1.9897275200409026,
]  # fmt: skip


def _cbf(gamma=0.3) -> BicycleNMPC:
    return BicycleNMPC(P, T, dataclasses.replace(CFG, cbf="substitution", cbf_gamma=gamma), backend="acados")


def test_cbf_variant_off_is_bit_identical_to_a7():
    assert NMPCConfig().cbf == "off"
    for m in (_fresh("acados"), BicycleNMPC(P, T, dataclasses.replace(CFG, cbf="off"), backend="acados")):
        _, res = _loop(
            m, lambda e: decel_reference(e, N=CFG.N), crossing_car(1.0, 4.0), [6.0, 0, 0, -9.0, 0, 0], 40
        )
        np.testing.assert_allclose([r.control.ax for r in res[::4]], A7_AX, rtol=0, atol=1e-12)
        assert all(r.control.delta == 0.0 for r in res[::4])


@pytest.mark.parametrize("gamma", [0.1, 0.3, 0.5])
def test_cbf_cutin_ttc_1p5_and_1p0_no_collision(gamma):
    for ttc in (1.5, 1.0):
        out = run_cutin_sweep("substitution", ttc, gamma)
        assert out["collisions"] == 0, (ttc, gamma, out)


def _first_step(m, cx):
    ego = EgoState(0.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0)
    car = ObjectState(1, ObjectClass.CAR, cx, 0.0, 0.0, 0.0, *CAR, 0.0, 0.0)
    return m.solve(ego, straight_reference(ego, 3.0, N=CFG.N), mu=1.0, obstacles=(car,))


def test_cbf_first_step_jump_not_larger_than_plain_on_infeasible_start():
    plain, cbf = _fresh("acados"), _cbf()
    _first_step(plain, 40.0)  # probe: the row sits `const` behind the car centre
    const = 40.0 - plain.last_rows[0, 0, 2]
    plain.reset()
    cx = 3.0 * CFG.dt - 0.5 + const  # node 1 is 0.5 m past the row: the ego starts inside the clearance
    a, b = _first_step(plain, cx), _first_step(cbf, cx)
    assert a.status != "fallback_brake" and b.status != "fallback_brake", (a.status, b.status)
    assert abs(b.control.delta) <= abs(a.control.delta) + 1e-9
    assert abs(b.control.ax) <= abs(a.control.ax) + 1e-9


def test_cbf_solve_time_recorded():
    out = run_cutin_sweep("substitution", 1.5, 0.3)
    assert 0.0 < out["solve_p50_ms"] <= out["solve_p99_ms"]
