"""C3: CARLA's measured yaw rate chatters at 6-10 Hz and the NMPC fed it straight into x0; a first-order low-pass on vy, r."""

import dataclasses

import numpy as np

from hybrid_av.mpc.nmpc import NMPCConfig, lowpass_vy_r
from hybrid_av.types import EgoState


def _ego(vy, r, t=0.0):
    return EgoState(t, 1.0, 2.0, 0.3, 10.0, vy, r, 0.5)


def test_default_is_off():
    assert NMPCConfig().state_lpf_tau == 0.0


def test_first_sample_passes_and_other_fields_untouched():
    out, mem = lowpass_vy_r(_ego(0.2, 0.1), None, 0.1, 0.05)
    assert (out.vy, out.r) == (0.2, 0.1) and mem == (0.2, 0.1)
    assert dataclasses.replace(out, vy=0.0, r=0.0) == dataclasses.replace(_ego(0.2, 0.1), vy=0.0, r=0.0)


def test_constant_signal_unchanged_and_10hz_chatter_attenuated():
    mem, rs = None, []
    for k in range(200):
        out, mem = lowpass_vy_r(_ego(0.05, 0.1 + 0.05 * (-1) ** k, 0.05 * k), mem, 0.1, 0.05)
        rs.append(out.r)
    tail = np.array(rs[100:])
    assert abs(tail.mean() - 0.1) < 2e-3
    assert np.ptp(tail) < 0.1 / 3  # input peak-to-peak 0.1
    assert abs(out.vy - 0.05) < 1e-9
