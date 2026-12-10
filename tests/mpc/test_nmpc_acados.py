import numpy as np
import pytest

pytest.importorskip("acados_template")
pytest.importorskip("casadi")

from hybrid_av.config import load_dataclass
from hybrid_av.mpc import nmpc
from hybrid_av.mpc.controller import Reference
from hybrid_av.mpc.nmpc import BicycleNMPC, NMPCConfig, to_legacy
from hybrid_av.mpc.qp import DIAG_FAMILIES
from hybrid_av.scenarios import make_scenario
from hybrid_av.types import EgoState
from hybrid_av.vehicle.params import TyreParams, VehicleParams
from tests.mpc.helpers import circle_reference, closed_loop, straight_reference

P, T = VehicleParams(), TyreParams()
CFG = load_dataclass(NMPCConfig, "configs/mpc/nmpc.yaml")


@pytest.fixture(scope="module")
def acados_nmpc() -> BicycleNMPC:
    return BicycleNMPC(P, T, CFG, backend="acados")


def _fresh(m: BicycleNMPC) -> BicycleNMPC:
    m.reset()
    return m


def _route_case(rng, route, v_max=15.0):
    """A random state near the route at a random s, and the route reference starting one tick ahead."""
    s0 = rng.uniform(0.0, route.length - 40.0)
    d = route.sample(np.array([s0]))
    lat, dpsi = rng.uniform(-0.5, 0.5), rng.uniform(-0.1, 0.1)
    vx = rng.uniform(3.0, v_max)
    x0 = np.array(
        [
            d["x"][0] - lat * np.sin(d["psi"][0]),
            d["y"][0] + lat * np.cos(d["psi"][0]),
            d["psi"][0] + dpsi,
            vx,
            rng.uniform(-0.2, 0.2),
            rng.uniform(-0.05, 0.05),
            rng.uniform(-0.05, 0.05),
            0.0,
        ]
    )
    v_ref = min(vx + rng.uniform(-1.0, 1.0), v_max)
    r = route.sample(s0 + v_ref * 0.05 * np.arange(1, CFG.N + 2))
    ref = Reference(
        r["x"], r["y"], r["psi"], np.full(CFG.N + 1, v_ref), r["kappa"], s0 + np.arange(CFG.N + 1)
    )
    return x0, ref


def test_to_legacy_order():
    x8 = np.arange(16.0).reshape(2, 8)  # [X, Y, psi, vx, vy, r, delta, ax]
    assert to_legacy(x8).tolist() == [[3, 4, 5, 0, 1, 2], [11, 12, 13, 8, 9, 10]]
    assert to_legacy(x8[0]).tolist() == [3, 4, 5, 0, 1, 2]


def test_rti_vs_ipopt_200_states(acados_nmpc):
    rng = np.random.default_rng(0)
    routes = [make_scenario("nominal", k, {"traffic": False}).route for k in range(5)]
    model = nmpc.build_model(P, T)
    rng_in = np.array([2 * CFG.delta_max, CFG.ax_max - CFG.ax_min])  # range of the commanded [delta, ax]
    err = []
    for i in range(200):
        x0, ref = _route_case(rng, routes[i % 5])
        Xi, _, status = nmpc.solve_ipopt(model, CFG, T, x0, ref, 1.0)
        assert status in nmpc._OK, status
        Xa, _, st = _fresh(acados_nmpc)._cold(x0, ref, 1.0)  # 5 RTI iterations from the kinematic roll-out
        assert st == 0
        err.append(np.abs(Xa[1, 6:8] - Xi[1, 6:8]) / rng_in)
    err = np.array(err)
    assert err.max() < 0.05, (err.max(axis=0), np.percentile(err, 99, axis=0))


def test_first_command_is_node1_state(acados_nmpc):
    m = _fresh(acados_nmpc)
    ego = EgoState(0.0, 0.0, 0.3, 0.0, 10.0, 0.0, 0.0)
    res = m.solve(ego, straight_reference(ego, 10.0, CFG.N), mu=1.0)
    assert res.control.delta == m._X[1, 6] and res.control.ax == m._X[1, 7]
    assert abs(res.control.delta) > 0  # the lateral offset made it steer


def test_reference_jump_triggers_reinit(acados_nmpc, monkeypatch):
    m = _fresh(acados_nmpc)
    x = np.array([10.0, 0, 0, 0, 0, 0])
    out = closed_loop(m, lambda e: straight_reference(e, 10.0, CFG.N), x, steps=20)
    assert "fallback_brake" not in list(out["status"])
    calls = []
    real = m._cold
    monkeypatch.setattr(m, "_cold", lambda *a, **k: calls.append(1) or real(*a, **k))
    xe = out["x"][-1]
    ego = EgoState(1.0, xe[3], xe[4], xe[5], xe[0], 0.0, 0.0)
    ref = straight_reference(ego, 10.0, CFG.N)
    jumped = Reference(ref.x, ref.y + 1.5, ref.psi, ref.v, ref.kappa, ref.s)
    res = [m.solve(ego, jumped, mu=1.0) for _ in range(2)]
    assert calls, "a 1.5 m reference jump must re-initialise"
    assert "solved" in [r.status for r in res]
    assert all(np.isfinite([r.control.delta, r.control.ax]).all() for r in res)


def test_first_tick_cold_start_finite(acados_nmpc):
    ego = EgoState(0.0, 3.0, -1.0, 0.4, 12.0, 0.3, 0.05)
    res = _fresh(acados_nmpc).solve(ego, circle_reference(ego, 40.0, 10.0, CFG.N), mu=0.5)
    assert res.status == "solved"
    assert np.isfinite([res.control.delta, res.control.ax]).all() and np.isfinite(res.predicted).all()


def test_status_mapping_failure_sequence(acados_nmpc):
    m = _fresh(acados_nmpc)
    ego = EgoState(0.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0)
    ref = straight_reference(ego, 10.0, CFG.N)
    assert m.solve(ego, ref, 1.0).status == "solved"
    bad = EgoState(0.0, np.nan, 0.0, 0.0, 10.0, 0.0, 0.0)
    assert [m.solve(bad, ref, 1.0).status for _ in range(3)] == [
        "fallback_shift",
        "fallback_shift",
        "fallback_brake",
    ]
    assert m.solve(ego, ref, 1.0).status == "solved"  # recovers through the re-initialisation


def test_predicted_shape_n_plus_1_by_6(acados_nmpc):
    ego = EgoState(0.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0)
    res = _fresh(acados_nmpc).solve(ego, straight_reference(ego, 10.0, CFG.N), 1.0)
    assert res.predicted.shape == (CFG.N + 1, 6)


def test_nmpc_closed_loop_circle_matches_ipopt_within_0p1m(acados_nmpc):
    R, v = 40.0, 10.0
    x0 = np.array([v, 0, 0, 0, 0, 0])

    def run(m):
        return closed_loop(m, lambda e: circle_reference(e, R, v, CFG.N), x0, steps=200)

    a = run(_fresh(acados_nmpc))
    i = run(BicycleNMPC(P, T, CFG, backend="ipopt"))
    assert "fallback_brake" not in list(a["status"])
    assert np.max(np.hypot(a["x"][:, 3] - i["x"][:, 3], a["x"][:, 4] - i["x"][:, 4])) < 0.1


_DIAG_KEYS = {"iter", "hit_cap", *(f"{a}_{f}" for a in ("act", "dual") for f in DIAG_FAMILIES)}


def _diag_run(m: BicycleNMPC, diagnostics: bool, v_ref: float, vx: float, ticks: int = 8):
    m.diagnostics = diagnostics
    _fresh(m)
    x, out = EgoState(0.0, 0.0, 0.0, 0.0, vx, 0.0, 0.0), []
    for _ in range(ticks):
        out.append(m.solve(x, straight_reference(x, v_ref, CFG.N), mu=1.0))
    m.diagnostics = False
    return out


def test_diagnostics_do_not_change_the_solution(acados_nmpc):
    off = _diag_run(acados_nmpc, False, 15.0, 2.0)
    on = _diag_run(acados_nmpc, True, 15.0, 2.0)
    assert all(r.diag is None for r in off)
    for a, b in zip(off, on, strict=True):
        assert (a.control, a.status) == (b.control, b.status)
        assert np.array_equal(a.predicted, b.predicted)


def test_diagnostics_report_a_binding_ax_bound(acados_nmpc):
    out = _diag_run(acados_nmpc, True, 15.0, 2.0)  # far below v_ref: the ax_max bound binds
    assert set(out[-1].diag) == _DIAG_KEYS
    assert out[0].diag["iter"] > 0
    assert max(r.diag["act_ax"] for r in out) >= 1 and max(r.diag["dual_ax"] for r in out) >= 1
    idle = _diag_run(acados_nmpc, True, 10.0, 10.0)  # on the reference: nothing binds
    assert sum(r.diag["act_steer"] + r.diag["act_fric"] + r.diag["act_obs"] for r in idle) == 0
