"""C3 (LTV): the same optional vy, r low-pass as the NMPC, applied at the start of solve."""

import numpy as np

from hybrid_av.mpc.controller import BicycleMPC, MPCConfig, Reference
from hybrid_av.types import EgoState
from hybrid_av.vehicle.params import VehicleParams


def _ref(n=21):
    z = np.zeros(n)
    s = np.arange(n) * 0.4
    return Reference(s, z, z, np.full(n, 8.0), z, s)


def _ego(r, t):
    return EgoState(t, 0.0, 0.0, 0.0, 8.0, 0.0, r, 0.0)


def _seen_r(tau):
    mpc = BicycleMPC(VehicleParams(), MPCConfig(state_lpf_tau=tau))
    seen = []
    orig = mpc._nominal
    mpc._nominal = lambda x0: (seen.append(x0[2]), orig(x0))[1]
    for k in range(6):
        mpc.solve(_ego(0.1 * (-1) ** k, 0.05 * k), _ref(), 1.0)
    return seen


def test_default_off_and_passthrough():
    assert MPCConfig().state_lpf_tau == 0.0
    assert max(abs(r) for r in _seen_r(0.0)) > 0.08  # chatter reaches the QP unfiltered


def test_tau_filters_and_reset_clears():
    assert max(abs(r) for r in _seen_r(0.2)[1:]) < 0.06
    mpc = BicycleMPC(VehicleParams(), MPCConfig(state_lpf_tau=0.2))
    mpc.solve(_ego(0.1, 0.0), _ref(), 1.0)
    mpc.reset()
    assert mpc._lpf is None
