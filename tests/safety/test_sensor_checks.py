from dataclasses import replace
from pathlib import Path

import numpy as np
import yaml

from hybrid_av.safety.odd import OddInputs, OddMonitor
from hybrid_av.safety.sensor_checks import FrozenDetector, StaleDetector, image_hash, lidar_hash
from hybrid_av.safety.supervisor import Supervisor, fault_names
from hybrid_av.safety.watchdog import Watchdog, load_specs
from hybrid_av.types import EgoState

WATCHDOG = Path("configs/safety/watchdog.yaml")
CFG = {**yaml.safe_load(Path("configs/safety/odd.yaml").read_text()),
       **yaml.safe_load(Path("configs/safety/supervisor.yaml").read_text())}  # fmt: skip
EGO = EgoState(0.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0)


def test_stale_detected_within_0_4s():
    rng = np.random.default_rng(0)
    for t0 in rng.uniform(2.0, 4.0, 20).round(4) + 0.013:  # not multiples of 0.05 s
        det, mon, sup = StaleDetector({"camera": 1, "lidar": 1}), OddMonitor(CFG), Supervisor("l4", CFG, 10.0)
        delay = None
        for k in range(120):  # 20 Hz ticks, supervisor at every second tick
            t = k * 0.05
            stale = det.update(k, {"lidar"} | ({"camera"} if t < t0 else set()))
            if k % 2:
                continue
            alive = {"camera": "camera" not in stale, "lidar": True}
            x = OddInputs(t, 0.8, 15.0, True, None, None, True, True, 0.1, 0.0, alive, 0, 0)
            keep = {"camera": True, "lidar": True}  # camera loss is degradable in l4: no ODD exit
            o = sup.step(
                t,
                mon.update(replace(x, sensor_alive=keep)),
                fault_names(x, frozenset(), CFG),
                False,
                EGO,
                None,
            )
            if delay is None and "camera_lost" in o.cause:
                delay = t - t0
        assert delay is not None and delay < 0.4, (t0, delay)


def test_stale_detector_flags_after_4_ticks_and_recovers():
    d = StaleDetector({"s": 1})
    assert all(not d.update(k, {"s"}) for k in range(5))
    assert [bool(d.update(k, set())) for k in range(5, 10)] == [False, False, False, True, True]
    assert not d.update(10, {"s"})


def test_frozen_hash():
    img = np.random.default_rng(1).integers(0, 255, (360, 640, 3), dtype=np.uint8)
    assert image_hash(img) == image_hash(img.copy())
    f = FrozenDetector()
    assert [f.update("cam", image_hash(img), 5.0) for _ in range(3)] == [False, False, True]
    img2 = img.copy()
    rows, cols = np.linspace(0, 359, 16).astype(int), np.linspace(0, 639, 16).astype(int)
    img2[rows[3], cols[4]] ^= 0xFF  # one pixel of the downsample
    assert image_hash(img2) != image_hash(img)
    assert not f.update("cam", image_hash(img2), 5.0)  # resets the run
    assert not f.update("cam", image_hash(img2), 5.0) and f.update("cam", image_hash(img2), 5.0)
    pts = np.random.default_rng(2).normal(size=(500, 4)).astype(np.float32)
    p2 = pts.copy()
    p2[10, 0] += 1.0
    assert lidar_hash(pts) == lidar_hash(pts.copy()) and lidar_hash(pts) != lidar_hash(p2)
    p3 = pts.copy()
    p3[100, 0] += 1.0  # beyond the first 64 points, same count
    assert lidar_hash(p3) == lidar_hash(pts)


def test_frozen_check_off_at_standstill():
    f, h = FrozenDetector(), b"same"
    assert not any(f.update("cam", h, 0.0) for _ in range(100))


def test_frozen_gate_edge_1_mps():
    f = FrozenDetector()
    assert not any(f.update("cam", b"x", 0.9) for _ in range(10))
    f = FrozenDetector()
    assert [f.update("cam", b"x", 1.1) for _ in range(3)] == [False, False, True]
    f = FrozenDetector()  # standstill, then moving: the run starts fresh
    [f.update("cam", b"x", 0.0) for _ in range(10)]
    assert not f.update("cam", b"x", 5.0)


def _wd_states(ticks):
    wd, out = Watchdog(load_specs(WATCHDOG)), []
    for k in ticks:
        for s in wd._nodes.values():
            if k % s.spec.period_ticks == 0:
                wd.on_output(s.spec.node, k)
        wd.on_tick_released(k)
        out += wd.states().values()
    return set(out)


def test_node_kill_dead_within_0_3s():
    wd = Watchdog(load_specs(WATCHDOG))
    dead_at = {}
    for k in range(200):
        for s in wd._nodes.values():
            if (k < 100 or s.spec.node != "planner_node") and k % s.spec.period_ticks == 0:
                wd.on_output(s.spec.node, k)
        wd.on_tick_released(k)
        if wd.states()["planner_node"] == "DEAD":
            dead_at.setdefault("planner_node", k)
    assert (dead_at["planner_node"] - 98) * 0.05 <= 0.3 + 1e-9  # last output at tick 98 (period 2)


def test_critical_nodes_publish_at_least_10hz():
    crit = {s.node: s for s in load_specs(WATCHDOG) if s.critical}
    assert set(crit) == {
        "localization_node", "fusion_localization_node", "mpc_node", "planner_node", "detection_node", "tracker_node",
    }  # fmt: skip
    assert all(20.0 / s.period_ticks >= 10.0 for s in crit.values())


def test_no_false_positive_clean_stream():
    rng = np.random.default_rng(3)
    stale, frozen, wd = (
        StaleDetector({"camera": 1, "lidar": 1}),
        FrozenDetector(),
        Watchdog(load_specs(WATCHDOG)),
    )
    img = rng.integers(0, 255, (72, 128, 3), dtype=np.uint8)
    for k in range(12000):  # 10 minutes at 20 Hz; the last-but-one minute is a standstill
        v = 0.0 if 9000 <= k < 10200 else 8.0
        frame = img if v == 0.0 else np.clip(img + rng.integers(0, 8, img.shape), 0, 255).astype(np.uint8)
        assert not stale.update(k, {"camera", "lidar"})
        assert not frozen.update("camera", image_hash(frame), v)
        for s in wd._nodes.values():
            if k % s.spec.period_ticks == 0:
                wd.on_output(s.spec.node, k)
        wd.on_tick_released(k)
        assert set(wd.states().values()) == {"OK"}


def test_slow_ticks_not_dead():
    assert _wd_states(range(60)) == {"OK"}  # wall time is no input
