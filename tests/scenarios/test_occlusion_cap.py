import importlib.util
from pathlib import Path

import numpy as np
import pytest

from hybrid_av.mpc.controller import MPCConfig
from hybrid_av.planning.reference import ReferenceConfig
from hybrid_av.planning.route import RouteBuilder
from hybrid_av.stack import AutonomyStack, occlusion_speed_cap
from hybrid_av.types import ObjectClass, ObjectState, PolicyAction
from hybrid_av.vehicle.actuation import LongitudinalMap
from hybrid_av.vehicle.params import VehicleParams
from tests.test_stack import _obs_on

ROOT = Path(__file__).resolve().parents[2]


def test_cap_formula():
    assert occlusion_speed_cap(27.0, 2.0, 3.0, 4.0) == pytest.approx(np.sqrt(2 * 2.0 * 24.0))
    assert occlusion_speed_cap(3.0, 2.0, 3.0, 4.0) == 4.0  # inside the margin: creep floor
    assert occlusion_speed_cap(0.0, 2.0, 3.0, 4.0) == 4.0
    assert occlusion_speed_cap(np.inf, 2.0, 3.0, 4.0) == np.inf  # no occluder: no cap


def _parked(s, lateral):
    return ObjectState(1, ObjectClass.CAR, s, lateral, 0.75, 0.0, 4.5, 1.9, 1.5, 0.0, 0.0)


def _ref_v(flag, objects):
    r = RouteBuilder.straight(200, 13.89)
    st = AutonomyStack(VehicleParams(), LongitudinalMap(), MPCConfig(), ReferenceConfig(), occlusion_cap=flag)
    st.reset(r)
    return st.act(_obs_on(r, s=40.0, vx=12.0, objects=objects), PolicyAction(1.0, 0.0, 0.0)).reference.v


def test_flag_off_ignores_occluders_on_removed_flag_on_caps():
    car = [_parked(60.0, 2.75)]
    assert np.array_equal(_ref_v(False, car), _ref_v(False, []))
    assert _ref_v(True, car).max() < _ref_v(False, car).max()
    assert np.array_equal(_ref_v(True, []), _ref_v(False, []))  # nothing parked: unchanged


def test_cap_ignores_boxes_beyond_the_adjacent_lane_edge():
    assert np.array_equal(
        _ref_v(True, [_parked(60.0, 4.6)]), _ref_v(True, [])
    )  # next lane's far side: no cap
    assert _ref_v(True, [_parked(60.0, -2.75)]).max() < _ref_v(True, []).max()  # the other side counts


def _ped(y, vy, s=60.0):
    return ObjectState(3, ObjectClass.PEDESTRIAN, s, y, 0.0, 0.0, 0.5, 0.5, 1.7, 0.0, vy)


def test_visible_pedestrian_walking_into_the_lane_keeps_the_cap():
    free = _ref_v(True, []).max()
    assert _ref_v(True, [_ped(-3.5, 1.4)]).max() < free  # in the lane by the time the ego arrives
    assert _ref_v(False, [_ped(-3.5, 1.4)]).max() == free  # flag off: unchanged
    assert _ref_v(True, [_ped(6.0, 0.0)]).max() == free  # standing well off the lane
    assert _ref_v(True, [_ped(3.5, 0.0)]).max() < free  # standing at the kerb: it may step out, creep past
    assert _ref_v(True, [_ped(5.0, 1.4)]).max() == free  # walking away
    assert _ref_v(True, [_ped(-0.2, 0.0, s=80.0)]).max() < free  # standing in the lane


def test_previously_failing_seeds_no_longer_collide():
    spec = importlib.util.spec_from_file_location("run_x7_matrix", ROOT / "scripts/run_x7_matrix.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    cfg = m.load_config(ROOT / "configs/eval/x7_scenarios.yaml")
    pol = ROOT / "results/litesim/phase3/actor_final.pt"
    for seed in (50005, 50026):
        row = m.litesim_episode(
            {"family": "occluded_pedestrian", "mode": "l4", "seed": seed, "fault": None}, cfg, policy=pol
        )
        assert row["at_fault"] == 0, seed


def test_pedestrian_in_the_lane_inside_the_stop_margin_still_brakes_to_a_stop():
    # the 2 m margin line is already behind the ego: it must not be dropped (50008 eased the brake and hit)
    ped = _ped(-1.2, 1.4, s=43.5)
    assert _ref_v(True, [ped])[-1] < 1.0
    assert _ref_v(False, [ped])[-1] > 5.0


def test_cap_beside_a_kerb_pedestrian_is_reached_with_hard_braking_not_comfort():
    # ego 12 m/s, kerb pedestrian 15 m ahead: the comfort ramp (2 m/s2) only reaches 10 m/s in the horizon
    assert _ref_v(True, [_ped(3.5, 0.0, s=55.0)])[-1] < 8.5
    assert _ref_v(False, [_ped(3.5, 0.0, s=55.0)])[-1] > 9.9
