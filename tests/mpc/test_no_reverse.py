import numpy as np

from hybrid_av.mpc.controller import BicycleMPC, MPCConfig, Reference
from hybrid_av.types import EgoState
from hybrid_av.vehicle.dynamics import rk4_step
from hybrid_av.vehicle.params import VehicleParams

P = VehicleParams()


def _ramp_reference(e: EgoState, cfg: MPCConfig) -> Reference:
    """Straight lane y = 0 ahead, speed ramping from the ego's at 2 m/s2 (what the reference generator gives from rest)."""
    v = np.minimum(e.vx + 2.0 * np.arange(cfg.N + 1) * cfg.dt, 10.0)
    x = e.x + np.concatenate([[0.0], np.cumsum(v[:-1] * cfg.dt)])
    z = np.zeros(cfg.N + 1)
    return Reference(x=x, y=z, psi=z.copy(), v=v, kappa=z.copy(), s=x.copy())


def _run(cfg: MPCConfig, seconds: float = 12.0) -> tuple[float, float]:
    """From rest, 32 deg off heading and 1.3 m off the lane, with the brake and full lock applied (the 50005 state)."""
    m = BicycleMPC(P, cfg)
    x, u = np.array([0.0, 0.0, 0.0, 0.0, -1.3, -0.56]), np.array([-0.7, -2.3])
    for k in range(int(seconds / cfg.dt)):
        e = EgoState(k * cfg.dt, x[3], x[4], x[5], x[0], x[1], x[2])
        res = m.solve(e, _ramp_reference(e, cfg), mu=1.0)
        x = rk4_step(x, u, P, cfg.dt)
        x[0] = max(x[0], 0.0)  # the plant never reverses
        u = np.array([res.control.delta, res.control.ax])
    return float(x[0]), float(abs(x[4]))


def test_standstill_off_heading_restarts_with_creep_linearisation():
    v, lateral = _run(MPCConfig(creep_linearize=True))
    assert v > 2.0 and lateral < 1.0


def test_default_config_stays_stuck_at_rest_off_heading():  # the root cause: the plan reverses, so it brakes and locks
    assert _run(MPCConfig())[0] < 0.1


def test_creep_linearisation_is_off_for_a_small_heading_error():  # a stopped ego waiting at a junction must not change
    e = EgoState(0.0, 0.0, 0.0, 0.05, 0.0, 0.0, 0.0)
    ref = _ramp_reference(e, MPCConfig())
    a = BicycleMPC(P, MPCConfig(creep_linearize=True)).solve(e, ref, mu=1.0)
    b = BicycleMPC(P, MPCConfig()).solve(e, ref, mu=1.0)
    assert (a.control.delta, a.control.ax) == (b.control.delta, b.control.ax)
