import math

from hybrid_av.eval.supervisor import detection_delay
from hybrid_av.safety.supervisor import SupervisorOutput
from hybrid_av.sim.faults import FaultEvent


def log(*causes, state="NOMINAL"):
    return [SupervisorOutput(state, c, 0.0, 1.0, 1.0, "", False) for c in causes]


def test_detection_delay_names_fault_even_without_state_change():
    es = (FaultEvent("imu", "dropout", 0.25, None),)
    d = detection_delay(log("", "", "", "imu_lost", "imu_lost"), es)  # 10 Hz: index 3 is t = 0.3 s
    assert math.isclose(d["imu:dropout"], 0.05)
    assert d["imu:dropout"] < 0.5


def test_detection_delay_inf_when_never_named():
    es = (FaultEvent("camera", "frozen", 0.0, 1.0), FaultEvent("node:planner_node", "kill", 0.0, None))
    d = detection_delay(log("", "radar_one_lost"), es)
    assert d == {"camera:frozen": math.inf, "node:planner_node:kill": math.inf}


def test_detection_delay_matches_token_not_substring():
    es = (FaultEvent("radar:1", "dropout", 0.0, None),)
    assert detection_delay(log("radar_all_lost"), es)["radar:1:dropout"] == math.inf
