from pathlib import Path

import pytest
import yaml

from hybrid_av.safety.fallback import FallbackConfig, a_stop
from hybrid_av.safety.supervisor import Supervisor, mrm_decel
from hybrid_av.types import EgoState, OddStatus

CFG = yaml.safe_load(Path("configs/safety/supervisor.yaml").read_text())
FB = FallbackConfig()
IN, OUT = OddStatus(True, (), 0.8, 0.1), OddStatus(False, ("road",), 0.8, 0.1)
NONE = frozenset()


def ego(vx=10.0):
    return EgoState(0.0, 0.0, 0.0, 0.0, vx, 0.0, 0.0)


def sup(dist, planner="frenet", mode="l4"):
    return Supervisor(
        mode, {**CFG, "planner": planner}, shoulder_fn=None if dist is None else lambda e, p: dist
    )


def test_mrm_decel_capped_by_mu():
    assert mrm_decel("in_lane_stop", 0.3, CFG, FB) == pytest.approx(0.7 * 0.3 * 9.81)
    assert 25.0**2 / (2 * mrm_decel("in_lane_stop", 0.3, CFG, FB)) == pytest.approx(152, abs=1)
    assert mrm_decel("pull_over", 1.0, CFG, FB) == 3.0
    assert mrm_decel("in_lane_stop", 1.0, CFG, FB) == 4.0


def test_a_stop_mu_floor_finite():
    assert mrm_decel("in_lane_stop", 0.0, CFG, FB) == a_stop(0.0, FB) == pytest.approx(0.7 * 0.1 * 9.81)


def test_mrm_at_standstill_stops_immediately():
    s = sup(None)
    assert s.step(0.0, OUT, NONE, False, ego(0.05), None).state == "MRM"
    assert s.step(0.1, OUT, NONE, False, ego(0.05), None).state == "STOPPED"


def test_variant_in_lane_when_any_fault_active():
    for f in ("imu_lost", "camera_lost", "planner_dead"):
        assert sup(50.0).choose_variant(IN, frozenset({f}), ego(), None) == "in_lane_stop"
    assert sup(50.0).choose_variant(IN, NONE, ego(), None) == "pull_over"
    assert (
        sup(50.0).choose_variant(OddStatus(False, ("localisation",), 0.8, 0.9), NONE, ego(), None)
        == "in_lane_stop"
    )


def test_variant_in_lane_without_shoulder_fn():
    assert sup(None).choose_variant(IN, NONE, ego(), None) == "in_lane_stop"
    assert sup(50.0, planner="route").choose_variant(IN, NONE, ego(), None) == "in_lane_stop"
    assert sup(None).step(0.0, OUT, NONE, False, ego(), None).mrm_variant == "in_lane_stop"


def test_pull_over_shoulder_150m_boundary():
    assert sup(150.0).choose_variant(IN, NONE, ego(), None) == "pull_over"
    assert sup(150.1).choose_variant(IN, NONE, ego(), None) == "in_lane_stop"
    assert sup(150.0).step(0.0, OUT, NONE, False, ego(), None).mrm_variant == "pull_over"
    assert (
        sup(150.0).step(0.0, IN, frozenset({"planner_dead"}), False, ego(), None).mrm_variant
        == "in_lane_stop"
    )


def test_pullover_deadline_falls_back_to_in_lane():
    s = sup(100.0)  # the shoulder stays 100 m away: the lane change never completes
    assert s.step(0.0, OUT, NONE, False, EgoState(0, 0.0, 0, 0, 20.0, 0, 0), None).mrm_variant == "pull_over"
    far = EgoState(0, 99.0, 0, 0, 20.0, 0, 0)
    assert s.step(0.1, OUT, NONE, False, far, None).mrm_variant == "pull_over"
    past = EgoState(0, 100.0, 0, 0, 20.0, 0, 0)
    assert s.step(0.2, OUT, NONE, False, past, None).mrm_variant == "in_lane_stop"
    assert s.step(0.3, OUT, NONE, False, far, None).mrm_variant == "in_lane_stop"  # sticky


def test_pull_over_arrival_switches_to_in_lane_stop():
    pos = {"d": 100.0}
    s = Supervisor("l4", {**CFG, "planner": "frenet"}, shoulder_fn=lambda e, p: pos["d"])
    s.step(0.0, OUT, NONE, False, ego(20.0), None)
    pos["d"] = None  # on the shoulder
    near = EgoState(0, 40.0, 0, 0, 20.0, 0, 0)  # well before the deadline
    assert (
        s.step(0.1, OUT, NONE, False, near, None).mrm_variant == "in_lane_stop"
    )  # stop where it is: on the shoulder


def test_critical_during_pull_over_goes_in_lane():
    s = sup(100.0)
    assert s.step(0.0, OUT, NONE, False, ego(), None).mrm_variant == "pull_over"
    o = s.step(0.1, OUT, frozenset({"planner_dead"}), False, ego(), None)
    assert (o.state, o.mrm_variant) == ("MRM_IMMEDIATE", "in_lane_stop")


def test_hazard_lights_from_mrm_start():
    o = sup(None).step(0.0, OUT, NONE, False, ego(), None)
    assert (o.state, o.hazard_lights) == ("MRM", True)
