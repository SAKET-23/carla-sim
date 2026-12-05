from pathlib import Path

import numpy as np
import pytest
import yaml

from hybrid_av.safety.odd import OddInputs
from hybrid_av.safety.supervisor import Supervisor, fault_names
from hybrid_av.sim.scripted_driver import ScriptedDriver
from hybrid_av.types import EgoState, OddStatus

CFG = yaml.safe_load(Path("configs/safety/supervisor.yaml").read_text())
ODD = yaml.safe_load(Path("configs/safety/odd.yaml").read_text())
IN, OUT = OddStatus(True, (), 0.8, 0.1), OddStatus(False, ("road",), 0.8, 0.1)
NONE = frozenset()
ALL_FAULTS = sorted(
    ["camera_lost", "lidar_lost", "radar_all_lost", "radar_one_lost", "gnss_lost", "imu_lost"]
    + ["localization_dead", "controller_dead", "planner_dead", "detection_dead", "tracker_dead"]
)
MODES = pytest.mark.parametrize("mode", ["l3", "l4"])


def ego(vx=10.0):
    return EgoState(0.0, 0.0, 0.0, 0.0, vx, 0.0, 0.0)


class Rig:
    def __init__(self, mode="l3", tor_s=10.0, **cfg):
        self.sup, self.k, self.out = Supervisor(mode, {**CFG, **cfg}, tor_s), 0, None

    def step(self, odd=IN, faults=NONE, takeover=False, vx=10.0):
        self.out = self.sup.step(self.k * 0.1, odd, frozenset(faults), takeover, ego(vx), None)
        self.k += 1
        return self.out

    def run(self, n, **kw):
        return [self.step(**kw) for _ in range(n)]


def test_transition_nominal_critical_fault_mrm_immediate():
    for start in ("NOMINAL", "DEGRADED", "TOR", "MRM"):
        r = Rig("l3")
        if start == "DEGRADED":
            r.step(faults={"radar_all_lost"})
        if start == "TOR":
            r.step(odd=OUT)
        if start == "MRM":
            r.run(101, odd=OUT)
        assert r.sup.state == start
        o = r.step(faults={"planner_dead"})
        assert (o.state, o.mrm_variant, o.hazard_lights) == ("MRM_IMMEDIATE", "in_lane_stop", True)


def test_transition_nominal_odd_exit_l3_tor():
    o = Rig("l3").step(odd=OUT)
    assert (o.state, o.speed_scale, o.tor_remaining, o.cause) == ("TOR", 0.8, 10.0, "road")
    assert not o.hazard_lights


def test_transition_nominal_odd_exit_l4_mrm():
    o = Rig("l4").step(odd=OUT)
    assert (o.state, o.tor_remaining, o.hazard_lights, o.mrm_variant) == ("MRM", 0.0, True, "in_lane_stop")


def test_transition_nominal_degradable_degraded():
    o = Rig("l4").step(faults={"camera_lost"})
    assert (o.state, o.speed_scale, o.headway_scale) == ("DEGRADED", 0.7, 1.0)
    o = Rig("l4").step(faults={"radar_all_lost"})
    assert (o.state, o.speed_scale, o.headway_scale) == ("DEGRADED", 1.0, 1.5)


def test_transition_degraded_clear_1s_nominal():
    r = Rig("l4")
    r.step(faults={"camera_lost"})
    assert {o.state for o in r.run(9)} == {"DEGRADED"}
    o = r.step()
    assert (o.state, o.speed_scale, o.headway_scale) == ("NOMINAL", 1.0, 1.0)


def test_degraded_hold_restarts_when_fault_returns():
    r = Rig("l4")
    r.step(faults={"camera_lost"})
    r.run(9)
    r.step(faults={"camera_lost"})
    assert {o.state for o in r.run(9)} == {"DEGRADED"}
    assert r.step().state == "NOMINAL"


def test_degraded_then_odd_exit_leaves_degraded():
    r = Rig("l3")
    r.step(faults={"radar_all_lost"})
    assert r.step(odd=OUT, faults={"radar_all_lost"}).state == "TOR"


def test_transition_tor_takeover_manual():
    r = Rig("l3")
    r.step(odd=OUT)
    assert r.step(odd=OUT, takeover=True).state == "MANUAL"


def test_transition_tor_countdown_mrm():
    r = Rig("l3")
    outs = r.run(101, odd=OUT)  # step 0 raises the TOR, step 100 is the 100th after it
    assert {o.state for o in outs[:100]} == {"TOR"}
    assert outs[99].tor_remaining == pytest.approx(0.1)
    assert (outs[100].state, outs[100].tor_remaining, outs[100].hazard_lights) == ("MRM", 0.0, True)


def test_transition_mrm_takeover_manual_l3_only():
    r = Rig("l3")
    r.run(101, odd=OUT)
    assert r.step(odd=OUT, takeover=True).state == "MANUAL"


def test_transition_mrm_speed_zero_stopped():
    r = Rig("l4")
    r.step(odd=OUT)
    assert r.step(odd=OUT, vx=0.10).state == "MRM"
    o = r.step(odd=OUT, vx=0.09)
    assert (o.state, o.hazard_lights) == ("STOPPED", True)
    r = Rig("l3")
    r.step(faults={"controller_dead"})
    assert r.step(faults={"controller_dead"}, vx=0.0).state == "STOPPED"  # MRM_IMMEDIATE too


def test_no_exit_from_tor_but_manual_or_mrm():
    rng = np.random.default_rng(0)
    for _ in range(1000):
        r, seen = Rig("l3"), False
        for _ in range(250):
            faults = {f for f in ALL_FAULTS if rng.random() < 0.01}
            o = r.step(OUT if rng.random() < 0.3 else IN, faults, rng.random() < 0.02)
            if seen:
                assert o.state in {"TOR", "MANUAL", "MRM", "MRM_IMMEDIATE"}
            seen = seen or o.state == "TOR"


@pytest.mark.parametrize("tor_s", [10.0, 5.0])
def test_countdown_integer_steps_10s_and_5s(tor_s):
    n = round(tor_s * 10)
    for reaction, final, mrm in ((tor_s - 0.1, "MANUAL", False), (tor_s + 0.1, "MANUAL", True)):
        r, drv, states = Rig("l3", tor_s), ScriptedDriver(reaction), []
        r.step(odd=OUT)
        while r.sup.state in ("TOR", "MRM"):
            states.append(r.step(odd=OUT, takeover=drv.takeover(r.k * 0.1, r.sup.tor_start_t)).state)
        assert ("MRM" in states) is mrm and r.sup.state == final
        if mrm:
            assert states.index("MRM") == n - 1  # MRM at exactly tor_s after the TOR step


def test_takeover_same_step_as_expiry_wins():
    r = Rig("l3")
    r.run(100, odd=OUT)
    assert r.step(odd=OUT, takeover=True).state == "MANUAL"


def test_takeover_during_mrm_l4_ignored():
    r = Rig("l4")
    r.step(odd=OUT)
    assert {r.step(odd=OUT, takeover=True).state for _ in range(5)} == {"MRM"}


def test_takeover_during_mrm_goes_manual():
    r = Rig("l3")
    r.run(101, odd=OUT)
    assert r.step(takeover=True).state == "MANUAL"


def test_takeover_during_mrm_immediate_ignored():
    r = Rig("l3")
    r.step(faults={"planner_dead"})
    assert r.step(faults={"planner_dead"}, takeover=True).state == "MRM_IMMEDIATE"


def test_flickering_odd_reaches_mrm_once():
    r, states = Rig("l3"), []
    for k in range(101):
        states.append(r.step(odd=OUT if (k // 5) % 2 == 0 else IN).state)
    assert states[0] == "TOR" and states[100] == "MRM"
    assert set(states[:100]) == {"TOR"} and states.count("MRM") == 1
    assert [s for s in states if s == "NOMINAL"] == []


def test_critical_during_tor_goes_mrm_immediate():
    r = Rig("l3")
    r.run(30, odd=OUT)
    assert r.step(odd=OUT, faults={"localization_dead"}).state == "MRM_IMMEDIATE"


@pytest.mark.parametrize("terminal", ["MANUAL", "STOPPED"])
def test_terminal_states_ignore_faults(terminal):
    r = Rig("l3")
    r.step(odd=OUT)
    if terminal == "MANUAL":
        r.step(odd=OUT, takeover=True)
    else:
        r.step(faults={"planner_dead"})
        r.step(vx=0.0)
    assert r.sup.state == terminal
    for faults in (NONE, {"planner_dead"}, {"camera_lost"}):
        assert r.step(odd=OUT, faults=faults, takeover=True).state == terminal


@MODES
def test_planner_death_is_critical(mode):
    assert Rig(mode).step(faults={"planner_dead"}).state == "MRM_IMMEDIATE"


def test_lidar_lost_class_depends_on_localisation():
    assert Rig("l3").step(faults={"lidar_lost"}).state == "TOR"
    assert Rig("l3", localization_uses_lidar=True).step(faults={"lidar_lost"}).state == "MRM_IMMEDIATE"
    assert Rig("l3", lidar_lost_with_stereo="degraded").step(faults={"lidar_lost"}).state == "DEGRADED"
    both = Rig("l3", lidar_lost_with_stereo="degraded", localization_uses_lidar=True)
    assert both.step(faults={"lidar_lost"}).state == "MRM_IMMEDIATE"  # localisation dependence wins


def test_detection_and_tracker_dead_class_depends_on_mapping():
    for f in ("detection_dead", "tracker_dead"):
        assert Rig("l3").step(faults={f}).state == "MRM_IMMEDIATE"
        assert Rig("l3", mapping_on=True).step(faults={f}).state == "TOR"


@MODES
def test_camera_and_lidar_lost_critical(mode):
    assert Rig(mode).step(faults={"camera_lost", "lidar_lost"}).state == "MRM_IMMEDIATE"


def test_notes_do_not_change_state():
    o = Rig("l3").step(faults={"radar_one_lost", "imu_lost", "gnss_lost"})
    assert (o.state, o.speed_scale, o.cause) == ("NOMINAL", 1.0, "gnss_lost,imu_lost,radar_one_lost")


def test_scales_combine_by_minimum():
    r = Rig(
        "l3",
        lidar_lost_with_stereo="degraded",
        degraded={**CFG["degraded"], "lidar_lost": {"speed_scale": 0.7}},
    )
    assert r.step(faults={"lidar_lost"}).speed_scale == 0.7
    assert r.step(odd=OUT, faults={"lidar_lost"}).speed_scale == 0.7  # TOR 0.8, degraded 0.7
    assert Rig("l3").step(odd=OUT).speed_scale == 0.8


def test_cause_lists_all_active():
    odd = OddStatus(False, ("friction",), 0.2, 0.1)
    assert Rig("l4").step(odd=odd, faults={"camera_lost"}).cause == "camera_lost,friction"
    assert Rig("l4").step().cause == ""


def inputs(**kw):
    d = {
        "t": 0.0, "mu_est": 0.8, "speed_limit_ahead": 15.0, "lane_present": True, "camera_conf": None,
        "camera_sat": None, "lidar_ok": True, "radar_ok": True, "loc_sigma": 0.1, "gnss_age": 0.0,
        "sensor_alive": {}, "deadline_misses_100": 0, "planner_no_solution_2s": 0,
    }  # fmt: skip
    d.update(kw)
    return OddInputs(**d)


def test_fault_names_from_inputs():
    cfg = {**CFG, "cam_conf_min": 0.5, "sat_max": 0.9}
    radar = {"radar_front": True, "radar_left": True}
    assert fault_names(inputs(), NONE, cfg) == NONE
    assert fault_names(inputs(sensor_alive={"camera": False}), NONE, cfg) == {"camera_lost"}
    assert fault_names(inputs(camera_conf=0.4), NONE, cfg) == {"camera_lost"}
    assert fault_names(inputs(camera_conf=0.6, camera_sat=0.9), NONE, cfg) == {"camera_lost"}
    assert fault_names(inputs(camera_conf=0.6, camera_sat=0.5), NONE, cfg) == NONE
    assert fault_names(inputs(sensor_alive={"lidar": False}), NONE, cfg) == {"lidar_lost"}
    assert fault_names(inputs(lidar_ok=False), NONE, cfg) == {"lidar_lost"}
    assert fault_names(inputs(sensor_alive={**radar, "radar_left": False}), NONE, cfg) == {"radar_one_lost"}
    assert fault_names(inputs(sensor_alive=dict.fromkeys(radar, False)), NONE, cfg) == {"radar_all_lost"}
    assert fault_names(inputs(radar_ok=False), NONE, cfg) == {"radar_all_lost"}
    assert fault_names(inputs(sensor_alive={"gnss": False, "imu": False}), NONE, cfg) == {
        "gnss_lost",
        "imu_lost",
    }
    dead = frozenset({"planner_node", "mpc_node", "localization_node", "detection_node", "tracker_node"})
    assert fault_names(inputs(), dead, cfg) == {
        "planner_dead", "controller_dead", "localization_dead", "detection_dead", "tracker_dead",
    }  # fmt: skip
    assert fault_names(inputs(), frozenset({"other_node"}), cfg) == NONE


def test_scripted_driver_takeover_times():
    d = ScriptedDriver(1.5)
    assert not d.takeover(5.0 + 1.4, 5.0) and d.takeover(5.0 + 1.5, 5.0)
    assert not d.takeover(9.0, None)
    assert not ScriptedDriver(None).takeover(100.0, 0.0)


def test_shipped_config_tor_s_is_10():
    assert CFG["tor_s"] == 10.0


def test_mrm_never_before_tor_s_property():
    rng = np.random.default_rng(1)
    soft = ["camera_lost", "radar_all_lost", "radar_one_lost", "imu_lost", "gnss_lost"]
    for _ in range(1000):
        r, tor_k = Rig("l3"), None
        for k in range(250):
            faults = {f for f in soft if rng.random() < 0.02}
            o = r.step(OUT if rng.random() < 0.3 else IN, faults, rng.random() < 0.01)
            if o.state == "TOR" and tor_k is None:
                tor_k = k
            if o.state == "MRM":
                assert k - tor_k >= round(CFG["tor_s"] * 10)
            if o.state == "MANUAL":
                break
