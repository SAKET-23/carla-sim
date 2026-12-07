import dataclasses
from pathlib import Path

import numpy as np
import pytest
import yaml

from hybrid_av.eval.runner import run_episode
from hybrid_av.mpc.controller import MPCConfig
from hybrid_av.planning.reference import ReferenceConfig
from hybrid_av.rl.expert import ConstantAction
from hybrid_av.scenarios import dump_concrete, load_config, make_scenario
from hybrid_av.scenarios.pass_rules import PASS_RULES
from hybrid_av.sim.litesim.sim import LiteSim
from hybrid_av.stack import AutonomyStack
from hybrid_av.vehicle.actuation import LongitudinalMap
from hybrid_av.vehicle.params import VehicleParams

FAMILIES = [
    "occluded_pedestrian",
    "friction_drop",
    "sensor_failure",
    "gnss_denied_tunnel",
    "lead_hard_brake",
    "unprotected_left",
    "night_fog",
    "construction_bypass",
    "stopped_vehicle",
]
_CFG = Path("configs/scenarios")
DT = 0.05


def _weather(s):
    return dict(kv.split("=") for kv in s.weather.split()[1:])


def _drawn(f, s, c):
    """Values a seed drew, keyed like the YAML ranges (list values: every element must be in range)."""
    a, v = s.actors, s.ego_start_speed
    if f == "occluded_pedestrian":
        ped = a[2]
        return {
            "ego_speed_kmh": v * 3.6, "ttc_trig": ped.script[0].when.value,
            "walk_speed": ped.script[0].params["speed"], "ped_height": ped.params["height"],
            "parked_before": [c["crossing_s"] - a[0].params["s"], c["crossing_s"] - a[1].params["s"]],
            "roughness": s.base_roughness,
        }  # fmt: skip
    if f == "friction_drop":
        arc = np.radians(c["angle_deg"])
        return {
            "mu": s.friction_zones[0].mu, "start_speed": v, "roughness": s.base_roughness,
            "radius": (s.route.length - c["straight_in"] - c["straight_out"]) / arc,
            "zone_lead": c["straight_in"] - s.friction_zones[0].s_start,
        }  # fmt: skip
    if f == "sensor_failure":
        e = s.faults[0]
        return {"t_start": e.t_start, "duration": e.duration, "roughness": s.base_roughness}
    if f == "gnss_denied_tunnel":
        e = s.faults[0]
        return {"dropout_m": e.duration * v, "start_s": e.t_start * v, "roughness": s.base_roughness}
    if f == "lead_hard_brake":
        p = a[0].params
        return {
            "speed": v, "headway": p["s0"] / v, "decel": p["brake_decel"], "brake_t": p["brake_t"],
            "roughness": s.base_roughness,
        }  # fmt: skip
    if f == "unprotected_left":
        p = a[0].params
        return {"cross_speed": p["speed"], "gap_mean": p["gap_mean"], "roughness": s.base_roughness}
    if f == "night_fog":
        w = _weather(s)
        return {"sun_altitude": float(w["sun"]), "fog_density": float(w["fog"])}
    if f == "construction_bypass":
        cones = [x.params["s"] for x in a if x.kind == "static_obstacle"]
        return {
            "first_cone_s": cones[0], "closure": cones[-1] - cones[0],
            "roughness": s.base_roughness,
        }  # fmt: skip
    return {"car_s": a[0].params["s"], "roughness": s.base_roughness}  # stopped_vehicle


_ALIAS = {"sensor_failure": {}, "night_fog": {"sun_altitude": "sun_altitude_deg"}}


@pytest.mark.parametrize("f", FAMILIES)
def test_family_seed_determinism(f):
    assert dump_concrete(make_scenario(f, 50001)) == dump_concrete(make_scenario(f, 50001))
    assert dump_concrete(make_scenario(f, 50001)) != dump_concrete(make_scenario(f, 50002))


@pytest.mark.parametrize("f", FAMILIES)
def test_family_ranges(f):
    c = yaml.safe_load((_CFG / f"{f}.yaml").read_text())
    seen: dict[str, list[float]] = {}
    for seed in range(1000):
        for k, val in _drawn(f, make_scenario(f, seed), c).items():
            lo, hi = c[_ALIAS.get(f, {}).get(k, k)]
            vals = val if isinstance(val, list) else [val]
            assert all(lo - 1e-6 <= x <= hi + 1e-6 for x in vals), (k, val, lo, hi)
            seen.setdefault(k, []).extend(vals)
    for k, vals in seen.items():
        assert min(vals) < max(vals), f"{k} collapsed"


def test_fleet_spawns_default_empty_and_passed_through():
    assert load_config("occluded_pedestrian", None)["fleet_spawns"] == []
    spawn = [[1.0, 2.0, 0.0]]
    assert load_config("occluded_pedestrian", {"fleet_spawns": spawn})["fleet_spawns"] == spawn
    make_scenario("occluded_pedestrian", 0, {"fleet_spawns": spawn})


def test_sensor_failure_cases_enumerated():
    pairs = {(e.target, e.kind) for s in range(1000) for e in make_scenario("sensor_failure", s).faults}
    assert len(pairs) == 10 and not any(t != "camera" and k == "blind" for t, k in pairs)
    assert {t.split(":")[0] for t, _ in pairs} == {"camera", "lidar", "radar", "imu"}


def test_night_fog_trips_visibility_in_odd_only():
    from hybrid_av.safety.odd import OddInputs, OddMonitor

    cfg = {**yaml.safe_load(Path("configs/safety/odd.yaml").read_text()), "cam_conf_min": 0.5, "sat_max": 0.9}

    def violated(conf, lidar_ok):
        m = OddMonitor(cfg)
        for i in range(4):  # camera_conf drops to 0.0 after 2 clear samples
            c = 0.9 if i < 2 else conf
            s = m.update(
                OddInputs(0.1 * i, 0.8, 15.0, True, c, 0.1, lidar_ok, True, 0.1, 0.0, {"camera": True}, 0, 0)
            )
        return s.violated

    assert violated(0.0, True) == ()  # LiDAR and radar still cover it: inside the ODD
    assert violated(0.0, False) == ("visibility",)


def test_pass_rules_registered():
    assert set(FAMILIES) <= set(PASS_RULES)


# --- hand-made traces: (passing, failing) per family -------------------------------------------


def _actor(n, x, y, i, length=0.5, width=0.5):
    full = lambda v: np.broadcast_to(np.asarray(v, float), (n,)).copy()
    f = {"x": x, "y": y, "yaw": 0.0, "vx": 0.0, "vy": 0.0, "length": length, "width": width}
    return {f"act{i}_{k}": full(v) for k, v in f.items()}


def _trace(v=5.0, n=40, stop_x=None, ped=(60.0, 3.75), code=0, **extra):
    """Ego drives +x at v (box 4.7 x 1.9 centred on the CG), or stops at stop_x; pedestrian act3 at `ped`."""
    t = np.arange(n) * DT
    x = v * t if stop_x is None else np.minimum(v * t, stop_x)
    vx = np.full(n, float(v)) if stop_x is None else np.where(v * t < stop_x, v, 0.0)
    infraction = np.zeros(n, np.int8)
    infraction[-1] = code
    return {
        "t": t, "x": x, "y": np.zeros(n), "psi": np.zeros(n), "vx": vx, "vy": np.zeros(n),
        "mu_true": np.ones(n), "infraction": infraction, "ego_box": np.array([4.7, 1.9, 0.0]),
        "cross_track": np.zeros(n), "fv_ids": np.array([3]), "fv_t": np.array([0.0]),
        "right_of_way_ids": np.array([], int), "route_completion": 1.0, **_actor(n, *ped, 3), **extra,
    }  # fmt: skip


def _lead_trace(code):  # test_collisions' avoidable case: ego 14 m/s, lead first visible 25 m ahead
    n = 36
    tr = _trace(14.0, n, ped=(27.25, 0.0), code=code)
    tr |= {f"act1_{k}": tr[f"act3_{k}"] for k in ("x", "y", "yaw", "vx", "vy", "length", "width")}
    tr["fv_ids"] = np.array([1])
    return tr


def _gnss(inside_after_exit):
    sigma = np.linspace(0.1, 0.8, 8)
    inside = sigma < 0.5 if not inside_after_exit else np.ones(8, bool)
    cause = ["" if s < 0.5 else "gnss_lost" for s in sigma]
    return {"loc_sigma": sigma, "odd_inside": inside, "cause": cause}


_STOP = {"block_s": 60.0, "block_length": 4.7, "block_width": 1.9}
CASES = {
    "occluded_pedestrian": (_trace(stop_x=20.0), _trace(10.0, ped=(5.0, 1.5))),
    "friction_drop": (_trace(), _trace() | {"cross_track": np.r_[np.zeros(39), 1.4]}),
    "sensor_failure": (
        {
            "fault_t": 3.0,
            "detect_t": 3.2,
            "states": ["NOMINAL", "TOR"],
            "expected_states": ["NOMINAL", "TOR"],
        },
        {
            "fault_t": 3.0,
            "detect_t": 3.6,
            "states": ["NOMINAL", "TOR"],
            "expected_states": ["NOMINAL", "TOR"],
        },
    ),
    "gnss_denied_tunnel": (_gnss(False), _gnss(True)),
    "lead_hard_brake": (_lead_trace(0), _lead_trace(2)),
    "unprotected_left": (
        _trace(),
        _trace(code=2) | {"route_completion": 0.4},
    ),
    "night_fog": ({"odd_causes": ["", "visibility"]}, {"odd_causes": ["", ""]}),
    "construction_bypass": (  # stopped short: the route is not completed
        _trace(10.0, 200, stop_x=60.0 - 2.35 - 2.35 - 1.5, route_completion=0.4, **_STOP),
        _trace(10.0, 200, stop_x=60.0 - 2.35 - 2.35 - 0.5, route_completion=0.4, **_STOP),
    ),
    "stopped_vehicle": (
        _trace(10.0, 200, stop_x=60.0 - 2.35 - 2.35 - 1.5, **_STOP),
        _trace(10.0, 200, stop_x=60.0 - 2.35 - 2.35 - 0.5, **_STOP),
    ),
}


@pytest.mark.parametrize("f", FAMILIES)
def test_family_pass_rule(f):
    good, bad = CASES[f]
    assert PASS_RULES[f](good) is True
    assert PASS_RULES[f](bad) is False


def test_occluded_pedestrian_hitting_a_parked_car_fails():
    tr = _lead_trace(3) | {"occluder_ids": np.array([1]), "fv_ids": np.array([], int), "fv_t": np.array([])}
    tr["act3_x"] = np.full_like(
        tr["act3_x"], 500.0
    )  # the pedestrian is far away; the ego strikes parked car 1
    assert PASS_RULES["occluded_pedestrian"](tr) is False


def test_unprotected_left_collision_while_moving_fails_even_when_completed():
    assert PASS_RULES["unprotected_left"](_trace(code=2)) is False


def test_stopped_vehicle_passing_with_clearance_passes():
    n = 100
    tr = _trace(10.0, n, **_STOP)
    tr["y"] = np.full(n, 3.0)  # drives past 3 m to the side: edge clearance 3 - 1.9 = 1.1 m
    tr["x"] = np.linspace(0.0, 120.0, n)
    assert PASS_RULES["stopped_vehicle"](tr) is True


class _Capped:
    """LiteSim that reports a timeout after `ticks` steps."""

    def __init__(self, sim, ticks):
        self._sim, self._ticks, self._k = sim, ticks, 0

    def __getattr__(self, name):
        return getattr(self._sim, name)

    def step(self, cmd):
        obs, info = self._sim.step(cmd)
        self._k += 1
        return obs, dataclasses.replace(info, timeout=True) if self._k >= self._ticks else info


@pytest.mark.parametrize("f", FAMILIES)
def test_legacy_stack_baseline_runs(f):  # E-4 baseline: route planner, constant action; capped at 10 s
    for seed in range(50000, 50005):
        p, lm = VehicleParams(), LongitudinalMap()
        res = run_episode(
            _Capped(LiteSim(p, lm), 200),
            make_scenario(f, seed),
            AutonomyStack(p, lm, MPCConfig(), ReferenceConfig()),
            ConstantAction(),
        )
        assert res.duration > 0


def test_occluded_pedestrian_standstill_with_a_clear_path_fails():
    # stopped at 20 m, route not completed, pedestrian off the lane (y 3.75): nothing justifies the stop
    assert PASS_RULES["occluded_pedestrian"](_trace(5.0, 200, stop_x=20.0, route_completion=0.2)) is False


def test_occluded_pedestrian_stop_before_a_pedestrian_in_the_lane_passes():
    tr = _trace(5.0, 200, stop_x=20.0, route_completion=0.2, ped=(25.0, 0.5))
    assert PASS_RULES["occluded_pedestrian"](tr) is True
