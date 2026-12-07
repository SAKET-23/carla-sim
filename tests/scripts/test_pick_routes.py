import importlib.util
import math
from pathlib import Path

import yaml

_SPEC = importlib.util.spec_from_file_location(
    "pick_routes", Path(__file__).resolve().parents[2] / "scripts/pick_routes.py"
)
pick = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(pick)


def _run(tmp_path, towns, n, extra=()):
    out = tmp_path / "r.yaml"
    rc = pick.main(
        ["--towns", towns, "--n", str(n), "--set", "train", "--seed", "0", "--out", str(out), *extra]
    )
    return rc, yaml.safe_load(out.read_text()) if out.exists() else None


def test_round_robin_spreads_over_towns_and_obeys_rules(fake_carla, tmp_path, capsys):
    rc, doc = _run(tmp_path, "Town01,Town02,Town03_Opt,Town05", 10)
    assert rc == 0 and doc["set"] == "train" and len(doc["routes"]) == 10
    counts = {
        t: sum(r["town"] == t for r in doc["routes"]) for t in ("Town01", "Town02", "Town03_Opt", "Town05")
    }
    assert min(counts.values()) >= 2
    for r in doc["routes"]:
        assert len(r["start"]) == 4 and len(r["goal"]) == 3
        assert 300 <= r["length_m"] <= 800
        assert math.dist(r["start"][:2], r["goal"][:2]) >= 50
    assert capsys.readouterr().out.count("Town0") >= 10  # one summary line per route


def test_same_seed_same_routes(fake_carla, tmp_path):
    a = _run(tmp_path, "Town01", 3)[1]
    assert a == _run(tmp_path, "Town01", 3)[1]


def test_length_out_of_range_rejected(fake_carla, tmp_path):
    from tests.fakes.carla_fake.agents.navigation.local_planner import RoadOption

    mk = lambda x: (fake_carla.Map("m").get_waypoint(fake_carla.Location(x, 0, 0)), RoadOption.LANEFOLLOW)
    fake_carla.planner_trace = [mk(0), mk(900)]
    assert _run(tmp_path, "Town01", 1)[0] != 0


def test_unreachable_n_names_short_towns(fake_carla, tmp_path, capsys):
    rc, doc = _run(tmp_path, "Town01", 100000)
    assert rc != 0 and "Town01" in capsys.readouterr().err
    assert 0 < len(doc["routes"]) <= 400


def test_start_far_from_first_waypoint_rejected_like_the_simulator(fake_carla, tmp_path, capsys):
    from tests.fakes.carla_fake.agents.navigation.local_planner import RoadOption

    mk = lambda x: (fake_carla.Map("m").get_waypoint(fake_carla.Location(x, 500, 0)), RoadOption.LANEFOLLOW)
    fake_carla.planner_trace = [
        mk(0),
        mk(400),
    ]  # 400 m long, no lane change, but 480+ m from every spawn point
    rc, doc = _run(tmp_path, "Town01", 1)
    assert rc != 0 and doc["routes"] == []


def test_planner_built_at_the_simulators_resolution(fake_carla, tmp_path, monkeypatch):
    from hybrid_av.sim.carla_backend.scenario_setup import ROUTE_RESOLUTION
    from tests.fakes.carla_fake.agents.navigation import global_route_planner as grp

    seen = []
    init = grp.GlobalRoutePlanner.__init__
    monkeypatch.setattr(
        grp.GlobalRoutePlanner, "__init__", lambda self, w, res: (seen.append(res), init(self, w, res))[1]
    )
    _run(tmp_path, "Town01", 1)
    assert seen and set(seen) == {ROUTE_RESOLUTION}


def _light_at(monkeypatch, stop_s):
    from hybrid_av.sim.carla_backend.scenario_setup import LightOnRoute

    monkeypatch.setattr(pick, "route_lights", lambda world, wps: [LightOnRoute(object(), stop_s)])


def test_stop_line_near_start_rejected(fake_carla, tmp_path, monkeypatch):
    _light_at(monkeypatch, pick.MIN_FIRST_STOP_M - 1.0)
    rc, doc = _run(tmp_path, "Town01", 1)
    assert rc != 0 and doc["routes"] == []


def test_stop_line_beyond_min_first_stop_accepted(fake_carla, tmp_path, monkeypatch):
    _light_at(monkeypatch, pick.MIN_FIRST_STOP_M + 1.0)
    assert _run(tmp_path, "Town01", 1)[0] == 0


def _long_route(fake_carla, monkeypatch):
    """Every pair plans the same 1500 m route (the fake planner's start must match the spawn point otherwise)."""
    wps = [fake_carla.Map("m").get_waypoint(fake_carla.Location(i * 10.0, 0, 0)) for i in range(151)]
    monkeypatch.setattr(pick, "trace_waypoints", lambda *a, **k: wps)


def test_pick_routes_length_and_loop(fake_carla, tmp_path, monkeypatch):
    _long_route(fake_carla, monkeypatch)
    assert _run(tmp_path, "Town01", 1)[0] != 0  # 1500 m is outside the default 300-800 m
    rc, doc = _run(tmp_path, "Town01", 2, ["--length-m", "1000,3000"])
    assert rc == 0 and all(1000 <= r["length_m"] <= 3000 for r in doc["routes"])
    rc, doc = _run(tmp_path, "Town01", 2, ["--length-m", "1000,3000", "--loop"])
    assert rc == 0 and len(doc["routes"]) == 2
    rc, doc = _run(tmp_path, "Town01", 2, ["--length-m", "1600,3000"])  # nothing in range
    assert rc != 0 and doc["routes"] == []


def test_loop_pairs_offer_every_goal_within_the_close_distance(fake_carla):
    pts = [fake_carla.Transform(fake_carla.Location(x, 0, 0)) for x in (0.0, 5.0, 12.0)]
    got = [(s.location.x, g.location.x) for s, g in pick._pairs(pts, loop=True)]
    assert (0.0, 5.0) in got and (0.0, 12.0) in got  # not only the nearest goal


def test_ran_short_message_counts_rejection_reasons(fake_carla, tmp_path, capsys):
    args = ["--length-m", "5000,6000", "--loop"]
    rc, _ = _run(tmp_path, "Town01", 1, args)
    err = capsys.readouterr().err
    assert rc != 0 and "rejected" in err and "length" in err


def test_picked_start_is_the_snapped_start(fake_carla, tmp_path, monkeypatch):
    _long_route(fake_carla, monkeypatch)  # the route begins at the origin, far from every spawn point
    rc, doc = _run(tmp_path, "Town01", 1, ["--length-m", "1000,3000"])
    assert rc == 0 and doc["routes"][0]["start"][:2] == [0.0, 0.0]


def test_loop_routes_carry_via_points_on_the_ring(fake_carla, tmp_path, monkeypatch):
    seen = []
    wps = [fake_carla.Map("m").get_waypoint(fake_carla.Location(i * 10.0, 0, 0)) for i in range(101)]
    monkeypatch.setattr(pick, "trace_waypoints", lambda *a, **k: (seen.append(k["via"]), wps)[1])
    rc, doc = _run(tmp_path, "Town01", 1, ["--length-m", "900,1200", "--loop"])
    r = doc["routes"][0]
    assert rc == 0 and 2 <= len(r["via"]) <= 3 and 900 <= r["length_m"] <= 1200 and seen
    for v in r["via"]:  # the goal is within 15 m of the start spawn point
        assert pick.VIA_RING_M[0] - 15 <= math.dist(v[:2], r["goal"][:2]) <= pick.VIA_RING_M[1] + 15


def test_non_loop_route_has_no_via(fake_carla, tmp_path):
    rc, doc = _run(tmp_path, "Town01", 1)
    assert rc == 0 and "via" not in doc["routes"][0]


def test_u_turn_and_failed_leg_rejected_and_counted(fake_carla, tmp_path, monkeypatch, capsys):
    wps = [fake_carla.Map("m").get_waypoint(fake_carla.Location(i * 10.0, 0, 0)) for i in range(101)]
    for w, lane in zip(wps, [-1] * 50 + [1] * 51, strict=True):
        w.road_id, w.lane_id = 7, lane
    monkeypatch.setattr(pick, "trace_waypoints", lambda *a, **k: wps)
    assert _run(tmp_path, "Town01", 1, ["--length-m", "900,1200", "--loop"])[0] != 0
    assert "u_turn" in capsys.readouterr().err

    def boom(*a, **k):
        raise RuntimeError("no route")

    monkeypatch.setattr(pick, "trace_waypoints", boom)
    assert _run(tmp_path, "Town01", 1, ["--length-m", "900,1200", "--loop"])[0] != 0
    assert "trace_failed" in capsys.readouterr().err


def test_via_yaml_round_trips_into_the_scenario(tmp_path):
    from hybrid_av.scenarios import make_scenario
    from hybrid_av.sim.carla_backend.routes import carla_scenario

    f = tmp_path / "routes.yaml"
    route = {
        "town": "Town10HD_Opt",
        "start": [0, 0, 0, 0],
        "goal": [1, 0, 0],
        "via": [[100, 0, 0], [50, 90, 0]],
    }
    f.write_text(yaml.safe_dump({"nominal_urban": [route]}))
    sc = carla_scenario(make_scenario("nominal", 1), "nominal", 1, None, f, route_set="urban")
    assert sc.carla_route["via"] == route["via"]
