"""C5: at standstill behind a stopped object the QP returns MINSTEP; hold without calling the solver."""

import numpy as np
import pytest

from hybrid_av.mpc.controller import MPCConfig, Reference
from hybrid_av.mpc.nmpc import BicycleNMPC, NMPCConfig, should_hold
from hybrid_av.types import EgoState
from hybrid_av.vehicle.params import VehicleParams


def _ref(v, n=31):
    z = np.zeros(n)
    return Reference(np.arange(n) * 0.1, z, z, np.full(n, v), z, np.arange(n) * 0.1)


def test_default_is_off():
    assert NMPCConfig().standstill_hold is False


def test_hold_decision():
    c = NMPCConfig()
    assert should_hold(0.1, _ref(0.0).v, None, c)  # reference is stopped
    assert should_hold(-0.2, _ref(8.0).v, 1.0, c)  # stop line close
    assert not should_hold(0.1, _ref(8.0).v, None, c)  # asked to go
    assert not should_hold(0.1, _ref(8.0).v, 6.0, c)  # stop line far: creeping up to it
    assert not should_hold(0.5, _ref(0.0).v, 0.5, c)  # moving


def test_hold_returns_hold_without_solver():
    ego = EgoState(0.0, 0.0, 0.0, 0.0, 0.1, 0.0, 0.0, 0.0)
    nmpc = BicycleNMPC.__new__(BicycleNMPC)  # no casadi on the Mac: skip the model build
    nmpc.params, nmpc.cfg, nmpc._solver, nmpc._mc = (
        VehicleParams(),
        NMPCConfig(standstill_hold=True),
        None,
        MPCConfig(),
    )
    nmpc.diagnostics = False
    nmpc.reset()
    nmpc._ipopt = None  # would raise if called
    nmpc._u_applied = np.array([0.05, 0.0])
    res = nmpc.solve(ego, _ref(0.0), 1.0, specs=())
    assert res.status == "solved"
    assert res.control.delta == pytest.approx(0.05) and res.control.ax == nmpc.cfg.ax_min
    assert nmpc._reinit and nmpc._X is not None
