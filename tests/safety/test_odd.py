from pathlib import Path

import numpy as np
import pytest
import yaml

from hybrid_av.planning.route import RouteBuilder
from hybrid_av.safety.odd import OddInputs, OddMonitor, lookahead_m, road_ahead

CFG = yaml.safe_load(Path("configs/safety/odd.yaml").read_text())


def mon(**over):
    return OddMonitor({**CFG, "cam_conf_min": 0.5, "sat_max": 0.9, **over})


def inp(**kw):
    d = {
        "t": 0.0, "mu_est": 0.8, "speed_limit_ahead": 15.0, "lane_present": True, "camera_conf": None,
        "camera_sat": None, "lidar_ok": True, "radar_ok": True, "loc_sigma": 0.1, "gnss_age": 0.0,
        "sensor_alive": {"camera": True, "lidar": True}, "deadline_misses_100": 0, "planner_no_solution_2s": 0,
    }  # fmt: skip
    d.update(kw)
    return OddInputs(**d)


def run(m, n, **kw):
    s = None
    for _ in range(n):
        s = m.update(inp(**kw))
    return s


def test_road_dimension():
    m = mon()
    assert run(m, 5, speed_limit_ahead=25.0).inside
    m = mon()
    assert run(m, 1, speed_limit_ahead=25.1).inside
    assert run(m, 1, speed_limit_ahead=25.1).violated == ("road",)
    m = mon()
    assert run(m, 2, lane_present=False).violated == ("road",)


def test_road_lookahead_planned_exit():
    assert lookahead_m(25.0, 10.0, 4.0) == 328.125
    r = RouteBuilder.from_waypoints(np.array([[0.0, 0.0], [1000.0, 0.0]]), 15.0, 3.5)
    r.speed_limit[r.s > 500] = 30.0
    assert road_ahead(r, 0.0, lookahead_m(25.0), 300.0) == (False, 15.0)
    assert road_ahead(r, 0.0, lookahead_m(5.0), 300.0)[0] is True
    assert road_ahead(r, 400.0, 200.0, None) == (True, 30.0)


def test_friction_dimension():
    m = mon()
    assert run(m, 5, mu_est=0.30).inside
    m = mon()
    assert run(m, 2, mu_est=0.29).inside
    assert run(m, 1, mu_est=0.29).violated == ("friction",)


def test_visibility_dimension():
    assert run(mon(), 3, camera_conf=0.0, camera_sat=0.0).inside
    assert run(mon(), 3, camera_conf=0.0, radar_ok=False).violated == ("visibility",)
    assert run(mon(), 3, camera_conf=0.9, camera_sat=0.1, lidar_ok=False, radar_ok=False).inside
    assert run(mon(), 3, camera_conf=0.9, camera_sat=0.95, lidar_ok=False).violated == ("visibility",)
    assert run(mon(), 3, camera_conf=None, lidar_ok=False, radar_ok=False).inside


def test_localisation_dimension():
    assert run(mon(), 4, loc_sigma=0.49).inside
    m = mon()
    assert run(m, 1, loc_sigma=0.5).inside
    assert run(m, 1, loc_sigma=0.5).violated == ("localisation",) and m.cause == ""
    m = mon()
    assert run(m, 2, loc_sigma=0.6, gnss_age=0.0).violated == ("localisation",) and "gnss" not in m.cause
    m = mon()
    run(m, 2, loc_sigma=0.6, gnss_age=30.0)
    assert "gnss" in m.cause


def test_sensors_dimension():
    s = run(mon(), 1, sensor_alive={"camera": True, "lidar": False})
    assert s.violated == ("sensors",)


def test_compute_dimension():
    assert run(mon(), 1, deadline_misses_100=4).inside
    assert run(mon(), 1, deadline_misses_100=5).violated == ("compute",)


def test_planner_dimension():
    assert run(mon(), 1, planner_no_solution_2s=2).inside
    assert run(mon(), 1, planner_no_solution_2s=3).violated == ("planner",)


def test_debounce_and_hysteresis():
    m = mon()
    assert [run(m, 1, mu_est=0.1).inside for _ in range(3)] == [True, True, False]
    for _ in range(9):
        assert not run(m, 1).inside
    assert run(m, 1).inside
    m = mon()
    run(m, 3, mu_est=0.1)
    run(m, 9)
    assert not run(m, 1, mu_est=0.1).inside  # a bad sample resets the clean streak
    run(m, 8)
    assert not run(m, 1).inside  # 9 clean samples since the reset


def test_inside_iff_all_dimensions_inside_and_violated_lists_the_rest():
    s = run(mon(), 1)
    assert s.inside and s.violated == () and s.mu_est == 0.8 and s.loc_sigma == 0.1
    s = run(mon(), 3, mu_est=0.1, loc_sigma=0.9, deadline_misses_100=9)
    assert not s.inside and s.violated == ("friction", "localisation", "compute")


def test_null_threshold_with_camera_conf_raises():
    with pytest.raises(ValueError, match="cam_conf_min"):
        OddMonitor(CFG).update(inp(camera_conf=0.7))
    with pytest.raises(ValueError, match="sat_max"):
        OddMonitor({**CFG, "cam_conf_min": 0.5}).update(inp(camera_conf=0.7, camera_sat=0.1))
    OddMonitor(CFG).update(inp())  # None camera needs no threshold


def test_worst_case_delay_under_0_5s():
    for k in range(20):
        t_inj = 1.0 + 0.0237 * k + 0.05 * (k % 2)
        m, det = mon(), None
        for i in range(60):
            t = 0.1 * i  # monitor ticks every second 20 Hz tick
            if not m.update(inp(t=t, loc_sigma=0.9 if t >= t_inj else 0.1)).inside:
                det = t - t_inj
                break
        assert det is not None and det <= 0.2 + 1e-9
