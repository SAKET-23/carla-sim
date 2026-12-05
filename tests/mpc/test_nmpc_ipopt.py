import numpy as np
import pytest

pytest.importorskip("casadi")

from hybrid_av.config import load_dataclass
from hybrid_av.mpc import nmpc
from hybrid_av.mpc.controller import BicycleMPC, MPCConfig, Reference
from hybrid_av.mpc.nmpc import BicycleNMPC, NMPCConfig
from hybrid_av.types import EgoState
from hybrid_av.vehicle.params import TyreParams, VehicleParams
from tests.mpc.helpers import circle_reference, closed_loop, straight_reference

P, T = VehicleParams(), TyreParams()
CFG = load_dataclass(NMPCConfig, "configs/mpc/nmpc.yaml")


def _nmpc() -> BicycleNMPC:
    return BicycleNMPC(P, T, CFG, backend="ipopt")


def lane_change_reference(ego: EgoState, v: float, dy: float = 3.5, length: float = 40.0) -> Reference:
    """Smoothstep offset of dy over `length` m of x, starting one step ahead."""
    x = ego.x + ego.vx * 0.05 + v * np.arange(CFG.N + 1) * 0.05
    t = np.clip(x / length, 0.0, 1.0)
    y = dy * (3 * t**2 - 2 * t**3)
    yp = dy * (6 * t - 6 * t**2) / length * ((x > 0) & (x < length))
    ypp = dy * (6 - 12 * t) / length**2 * ((x > 0) & (x < length))
    return Reference(
        x=x, y=y, psi=np.arctan(yp), v=np.full_like(x, v), kappa=ypp / (1 + yp**2) ** 1.5, s=x.copy()
    )


def test_ipopt_tracks_straight():
    out = closed_loop(
        _nmpc(), lambda e: straight_reference(e, 10.0, CFG.N), np.array([10.0, 0, 0, 0, 0.3, 0]), steps=200
    )
    y = out["x"][:, 4]
    assert np.sqrt(np.mean(y[40:] ** 2)) < 0.05  # after the 2 s start-up transient
    assert "fallback_brake" not in list(out["status"])


def test_ipopt_tracks_circle():
    R, v = 40.0, 10.0
    out = closed_loop(
        _nmpc(), lambda e: circle_reference(e, R, v, CFG.N), np.array([v, 0, 0, 0, 0, 0]), steps=200
    )
    err = np.hypot(out["x"][:, 3], out["x"][:, 4] - R) - R
    assert np.mean(np.abs(err[40:])) < 0.1  # after the 2 s start-up transient


def test_ipopt_tracks_lane_change():
    out = closed_loop(
        _nmpc(), lambda e: lane_change_reference(e, 10.0), np.array([10.0, 0, 0, 0, 0, 0]), steps=120
    )
    assert np.max(out["x"][:, 4]) - 3.5 < 0.3
    u = out["u"]
    assert np.all(np.abs(u[:, 0]) <= 0.70 + 1e-6)
    assert np.all(np.abs(np.diff(np.vstack([[0.0, 0.0], u])[:, 0])) <= 0.15 + 1e-6)


def test_ipopt_matches_ltv_in_steady_driving():
    R, v = 40.0, 10.0
    x0 = np.array([v, 0, 0, 0, 0, 0])
    ltv = closed_loop(
        BicycleMPC(P, MPCConfig()), lambda e: circle_reference(e, R, v, MPCConfig().N), x0, steps=200
    )
    ipo = closed_loop(_nmpc(), lambda e: circle_reference(e, R, v, CFG.N), x0, steps=200)

    def rmse(o):
        return np.sqrt(np.mean((np.hypot(o["x"][40:, 3], o["x"][40:, 4] - R) - R) ** 2))

    assert abs(rmse(ipo) - rmse(ltv)) < 0.1


def test_first_command_is_node1_state(monkeypatch):
    seen = {}
    real = nmpc.solve_ipopt

    def spy(*a, **k):
        seen["X"], seen["U"], seen["status"] = real(*a, **k)
        return seen["X"], seen["U"], seen["status"]

    monkeypatch.setattr(nmpc, "solve_ipopt", spy)
    ego = EgoState(0.0, 0.0, 0.3, 0.0, 10.0, 0.0, 0.0)
    res = _nmpc().solve(ego, straight_reference(ego, 10.0, CFG.N), mu=1.0)
    assert res.control.delta == seen["X"][1, 6] and res.control.ax == seen["X"][1, 7]
    assert abs(res.control.delta) > 0  # the lateral offset made it steer


def test_x0_prev_command_in_state(monkeypatch):
    x0s = []
    real = nmpc.solve_ipopt

    def spy(model, cfg, tyre, x0, *a, **k):
        x0s.append(np.array(x0))
        return real(model, cfg, tyre, x0, *a, **k)

    monkeypatch.setattr(nmpc, "solve_ipopt", spy)
    m = _nmpc()
    ego = EgoState(0.0, 0.0, 0.3, 0.0, 10.0, 0.0, 0.0)
    r1 = m.solve(ego, straight_reference(ego, 10.0, CFG.N), mu=1.0)
    m.solve(ego, straight_reference(ego, 10.0, CFG.N), mu=1.0)
    assert x0s[0][6:8].tolist() == [0.0, 0.0]
    assert x0s[1][6:8].tolist() == [r1.control.delta, r1.control.ax]


def test_warm_start_unwrapped_at_heading_wrap():
    def ego_at(psi):
        return EgoState(0.0, 0.0, 0.0, psi, 10.0, 0.0, 0.0)

    def ref_at(psi):
        s = 10.0 * 0.05 * np.arange(CFG.N + 1)
        return Reference(
            s * np.cos(psi), s * np.sin(psi), np.full_like(s, psi), np.full_like(s, 10.0), np.zeros_like(s), s
        )

    nmpc._NLP_CACHE.clear()  # the assertion below reads every cached solver: drop those other tests' cold solves
    m = _nmpc()
    m.solve(ego_at(3.13), ref_at(3.13), 1.0)
    psi = 3.15 - 2 * np.pi  # the same heading wrapped to about -3.13
    res = m.solve(ego_at(psi), ref_at(psi), 1.0)
    assert res.status != "fallback_brake"
    assert max(v["solver"].stats()["iter_count"] for v in nmpc._NLP_CACHE.values()) <= 10
