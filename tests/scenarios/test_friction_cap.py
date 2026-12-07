import dataclasses

import numpy as np

from hybrid_av.mpc.controller import MPCConfig
from hybrid_av.planning.reference import ReferenceConfig
from hybrid_av.planning.route import RouteBuilder
from hybrid_av.stack import AutonomyStack
from hybrid_av.types import PolicyAction
from hybrid_av.vehicle.actuation import LongitudinalMap
from hybrid_av.vehicle.params import VehicleParams
from tests.test_stack import _obs_on


def _ref_v(cap, wetness):
    r = RouteBuilder.concat(
        RouteBuilder.straight(60, 13.89),
        RouteBuilder.arc(70.0, np.pi / 2, 13.89),
        RouteBuilder.straight(50, 13.89),
    )
    st = AutonomyStack(
        VehicleParams(), LongitudinalMap(), MPCConfig(), ReferenceConfig(), friction_cap_mu=cap
    )
    st.reset(r)
    obs = dataclasses.replace(_obs_on(r, s=50.0, vx=13.0), wetness=wetness)
    return st.act(obs, PolicyAction(1.0, 0.0, 0.0)).reference.v


def test_cap_lowers_curve_speed_only_with_the_wet_cue_and_the_flag():
    base = _ref_v(None, 1.0)
    assert _ref_v(0.2, 1.0).min() < base.min()  # wet cue + design mu: slower into the curve
    assert np.array_equal(_ref_v(0.2, 0.0), _ref_v(None, 0.0))  # dry road: untouched
    assert np.array_equal(_ref_v(None, 1.0), base)  # flag off: untouched
