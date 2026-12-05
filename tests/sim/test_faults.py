from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from hybrid_av.safety.odd import OddInputs, OddMonitor
from hybrid_av.safety.supervisor import Supervisor, fault_names
from hybrid_av.sim.faults import (
    FaultEvent,
    active_node_faults,
    apply_faults,
    cause_token,
    parse_event,
    relay_decision,
)
from hybrid_av.types import EgoState

SUP = yaml.safe_load(Path("configs/safety/supervisor.yaml").read_text())
ODD = {**yaml.safe_load(Path("configs/safety/odd.yaml").read_text()), "cam_conf_min": 0.5, "sat_max": 0.9}
EGO = EgoState(0.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0)
ALIVE = {
    "camera": True,
    "lidar": True,
    "radar": True,
    "radar:0": True,
    "radar:1": True,
    "imu": True,
    "gnss": True,
}


def base(**kw):
    d = {
        "t": 0.0, "mu_est": 0.8, "speed_limit_ahead": 15.0, "lane_present": True, "camera_conf": 0.9,
        "camera_sat": 0.1, "lidar_ok": True, "radar_ok": True, "loc_sigma": 0.1, "gnss_age": 0.0,
        "sensor_alive": dict(ALIVE), "deadline_misses_100": 0, "planner_no_solution_2s": 0,
    }  # fmt: skip
    return OddInputs(**{**d, **kw})


def ev(target, kind, t0=1.0, dur=2.0):
    return FaultEvent(target, kind, t0, dur)


def test_apply_faults_each_kind_and_window():
    x = base()
    for kind in ("dropout", "frozen"):
        assert apply_faults(x, (ev("camera", kind),), 1.5).sensor_alive["camera"] is False
        y = apply_faults(x, (ev("lidar", kind),), 1.5)
        assert (y.lidar_ok, y.sensor_alive["lidar"]) == (False, False)
    y = apply_faults(x, (ev("camera", "blind"),), 1.5)
    assert (y.camera_conf, y.camera_sat, y.sensor_alive["camera"]) == (0.0, 1.0, True)
    y = apply_faults(x, (ev("radar", "dropout"),), 1.5)
    assert (y.radar_ok, y.sensor_alive["radar"]) == (False, False)
    y = apply_faults(x, (ev("radar:1", "dropout"),), 1.5)
    assert (y.sensor_alive["radar:1"], y.sensor_alive["radar:0"]) == (False, True)
    assert apply_faults(x, (ev("imu", "dropout"),), 1.5).sensor_alive["imu"] is False
    y = apply_faults(x, (ev("gnss", "dropout"),), 2.0, gnss_sigma_rate=0.01)
    assert (y.sensor_alive["gnss"], y.gnss_age, y.loc_sigma) == (False, 1.0, pytest.approx(0.11))
    assert apply_faults(x, (ev("node:planner_node", "kill"),), 1.5) == x  # acts through active_node_faults
    for e in (ev("camera", "dropout"), ev("lidar", "frozen"), ev("gnss", "dropout")):
        assert apply_faults(x, (e,), 0.99) == x and apply_faults(x, (e,), 3.0) == x  # window is [t0, t0+dur)
    assert apply_faults(x, (ev("imu", "dropout", dur=None),), 1e6).sensor_alive["imu"] is False
    assert x.sensor_alive == ALIVE  # input untouched


def test_cause_token_names():
    got = [cause_token(ev(t, "dropout")) for t in ("camera", "lidar", "radar", "radar:2", "imu", "gnss")]
    assert got == ["camera_lost", "lidar_lost", "radar_all_lost", "radar_one_lost", "imu_lost", "gnss_lost"]
    assert cause_token(ev("node:planner_node", "kill")) == "planner_dead"
    assert cause_token(ev("node:mpc_node", "kill")) == "controller_dead"
    assert cause_token(ev("node:foo", "kill")) == "foo_dead"


def test_active_node_faults():
    es = (ev("node:planner_node", "kill"), ev("camera", "dropout"), ev("node:tracker_node", "kill", 5.0, 1.0))
    assert active_node_faults(es, 1.5) == {"planner_node"}
    assert active_node_faults(es, 5.5) == {"tracker_node"}
    assert active_node_faults(es, 0.0) == frozenset()


def test_relay_decision_and_parse():
    es = (parse_event("camera|frozen|2.0|3.0"), parse_event("lidar|dropout|0.5|inf"))
    assert es[0] == FaultEvent("camera", "frozen", 2.0, 3.0) and es[1].duration is None
    assert relay_decision(es, "camera", 1.0) == "pass"
    assert relay_decision(es, "camera", 2.0) == "freeze"
    assert relay_decision(es, "camera", 5.0) == "pass"
    assert relay_decision(es, "lidar", 1e6) == "drop"
    assert relay_decision(es, "radar", 3.0) == "pass"
    assert relay_decision((ev("camera", "blind"),), "camera", 1.5) == "blind"


def run(mode, events, secs=3.0, rate=0.0, cfg=None, hz=10):
    """Fault events -> OddMonitor + Supervisor at 10 Hz (the supervisor node's wiring); last state and cause."""
    cfg = {**ODD, **SUP, **(cfg or {})}
    sup, mon, o = Supervisor(mode, cfg, 10.0), OddMonitor(cfg), None
    for k in range(round(secs * hz)):
        t = k / hz
        x = apply_faults(base(t=t), events, t, rate)
        dead = active_node_faults(events, t)
        faults = fault_names(x, dead, cfg)
        keep = {  # same filter as SupervisorCore: degradable/note sensor losses do not also exit the ODD
            n: v for n, v in x.sensor_alive.items()
            if sup.fault_class({"camera": "camera_lost", "lidar": "lidar_lost", "gnss": "gnss_lost",
                                "imu": "imu_lost"}.get(n, "radar_one_lost")) in ("tor", "critical")
        }  # fmt: skip
        odd = mon.update(replace(x, sensor_alive=keep))
        o = sup.step(t, odd, faults, False, EGO, None)
    return o


# (events, expected L3 state, expected L4 state, token that must be in the cause), default configuration
TABLE = [
    ("camera:dropout", [ev("camera", "dropout")], "TOR", "DEGRADED", "camera_lost"),
    ("camera:frozen", [ev("camera", "frozen")], "TOR", "DEGRADED", "camera_lost"),
    ("camera:blind", [ev("camera", "blind")], "TOR", "DEGRADED", "camera_lost"),
    ("lidar:dropout", [ev("lidar", "dropout")], "TOR", "MRM", "lidar_lost"),
    ("lidar:frozen", [ev("lidar", "frozen")], "TOR", "MRM", "lidar_lost"),
    ("radar:dropout", [ev("radar", "dropout")], "DEGRADED", "DEGRADED", "radar_all_lost"),
    ("radar:0:dropout", [ev("radar:0", "dropout")], "NOMINAL", "NOMINAL", "radar_one_lost"),
    ("imu:dropout", [ev("imu", "dropout")], "NOMINAL", "NOMINAL", "imu_lost"),
    ("gnss:dropout", [ev("gnss", "dropout")], "NOMINAL", "NOMINAL", "gnss_lost"),
    ("camera+lidar", [ev("camera", "dropout"), ev("lidar", "dropout")], "MRM_IMMEDIATE", "MRM_IMMEDIATE", "lidar_lost"),
    ("node:planner_node", [ev("node:planner_node", "kill")], "MRM_IMMEDIATE", "MRM_IMMEDIATE", "planner_dead"),
    ("node:mpc_node", [ev("node:mpc_node", "kill")], "MRM_IMMEDIATE", "MRM_IMMEDIATE", "controller_dead"),
    ("node:localization_node", [ev("node:localization_node", "kill")], "MRM_IMMEDIATE", "MRM_IMMEDIATE", "localization_dead"),
    ("node:detection_node", [ev("node:detection_node", "kill")], "MRM_IMMEDIATE", "MRM_IMMEDIATE", "detection_dead"),
    ("node:tracker_node", [ev("node:tracker_node", "kill")], "MRM_IMMEDIATE", "MRM_IMMEDIATE", "tracker_dead"),
]  # fmt: skip


@pytest.mark.parametrize("name,events,l3,l4,token", TABLE, ids=[r[0] for r in TABLE])
def test_fault_reaches_expected_state(name, events, l3, l4, token):
    events = [FaultEvent(e.target, e.kind, 0.5, None) for e in events]
    for mode, want in (("l3", l3), ("l4", l4)):
        o = run(mode, events)
        assert o.state == want and token in o.cause.split(","), (name, mode, o)


def test_fault_state_with_config_variants():
    lidar = [FaultEvent("lidar", "dropout", 0.5, None)]
    for mode in ("l3", "l4"):
        assert run(mode, lidar, cfg={"localization_uses_lidar": True}).state == "MRM_IMMEDIATE"
        assert run(mode, lidar, cfg={"lidar_lost_with_stereo": "degraded"}).state == "DEGRADED"
    for node in ("detection_node", "tracker_node"):
        k = [FaultEvent(f"node:{node}", "kill", 0.5, None)]
        assert run("l3", k, cfg={"mapping_on": True}).state == "TOR"
        assert run("l4", k, cfg={"mapping_on": True}).state == "MRM"


def test_gnss_drift_exits_localisation_odd():
    gnss = [FaultEvent("gnss", "dropout", 0.5, None)]  # S6: sigma 0.1 + 0.01 m/s * t crosses 0.5 m
    for mode, want in (("l3", "TOR"), ("l4", "MRM")):
        o = run(mode, gnss, secs=45.0, rate=0.01)
        assert o.state == want and "localisation" in o.cause and "gnss_lost" in o.cause
