"""The three CARLA maneuver sets (carla_routes.yaml `*_maneuver`): routes, actors, gaps, time limits, site search."""

import dataclasses
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from hybrid_av.eval.criticality import min_time_headway
from hybrid_av.planning.lattice import LatticeConfig
from hybrid_av.scenarios import make_scenario
from hybrid_av.sim.carla_backend import scenario_setup
from hybrid_av.sim.carla_backend.client import CarlaSimConfig
from hybrid_av.sim.carla_backend.routes import carla_scenario
from hybrid_av.sim.carla_backend.scenario_setup import highway_sites, left_turn_sites, resolve_site
from hybrid_av.sim.carla_backend.sim import CarlaSim
from hybrid_av.sim.litesim.actors import ActorManager
from hybrid_av.stack import GAP_LAUNCH_DELAY_S, GAP_MARGIN_S
from hybrid_av.types import EgoState
from tests.sim.carla_backend.scenarios import straight_nominal

ROUTES = Path(__file__).resolve().parents[3] / "configs/scenarios/carla_routes.yaml"
SEEDS = range(9970, 9975)
EGO = EgoState(0.0, 0.0, 0.0, 0.0, 8.0, 0.0, 0.0)
# stack._gap_accept from standstill: launch delay, then 1.45 m/s2 over the far conflict point (<= 25 m with the car), margin
NEEDED_S = GAP_LAUNCH_DELAY_S + math.sqrt(2 * 25.0 / 1.45) + GAP_MARGIN_S


def _sc(family, seed):
    return carla_scenario(make_scenario(family, seed), family, seed, None, ROUTES, route_set="maneuver")


@pytest.mark.parametrize("family", ["merge_deadlock", "unprotected_left", "lane_change_gap"])
def test_maneuver_route_entry_builds(family):
    rc = _sc(family, 9970).carla_route
    assert rc["time_from_route"] and rc["town"].startswith("Town0")
    assert ("site" in rc) != ("start" in rc)  # a map search or coordinates, never both


@pytest.mark.parametrize("family", ["merge_deadlock", "unprotected_left"])
def test_junction_stream_leaves_a_gap_the_stack_accepts_after_a_wait(family):
    for seed in SEEDS:
        sc = _sc(family, seed)
        (stream,) = sc.actors
        t0, w = stream.params["hole"]
        assert w >= NEEDED_S + 1.0 and 20.0 <= t0 <= 40.0  # the ego has to wait for it; margin inside the gap
        mgr = ActorManager(sc, make_scenario(family, seed).route, np.random.default_rng(seed))
        arrivals: list[list[float]] = [
            [],
            [],
        ]  # per lane: conflict arrival of every car (spawn time + 80 m / speed)
        seen: set[int] = set()
        for k in range(int(70.0 / 0.05)):
            t = 0.05 * k
            for o in mgr.step(t, 0.05, EGO, 0.0):
                if o.id not in seen:
                    seen.add(o.id)
                    arrivals[o.id % 2].append(t + 80.0 / stream.params["speed"])
        for lane in arrivals:
            lane = np.array(lane)
            assert not ((lane > t0 + 0.1) & (lane < t0 + w - 0.1)).any()  # no car inside the designed gap ...
            assert (lane <= t0 + 0.1).any() and (
                lane >= t0 + w - 0.1
            ).any()  # ... which has traffic on both sides


def test_time_limit_adds_the_designed_wait(fake_carla):
    sc = _sc("merge_deadlock", 9970)
    wait = sum(sc.actors[0].params["hole"])
    sim = CarlaSim(CarlaSimConfig(sensors=None))
    try:
        route = {**straight_nominal(300.0).carla_route, "time_from_route": True}
        sim.reset(dataclasses.replace(sc, carla_route=route))
        r, lim = sim.route(), float(np.median(sim.route().speed_limit))
        assert sim._sc.time_limit == pytest.approx(r.length / (0.5 * lim) + 30.0 + wait)
        assert sim._sc.time_limit > r.length / lim + wait + 30.0  # cruise at the limit, the wait, and margin
    finally:
        sim.close()


def test_highway_traffic_fills_all_lanes_at_highway_speed_with_a_safe_gap():
    lat = LatticeConfig()
    for seed in SEEDS:
        sc = _sc("lane_change_gap", seed)
        assert sc.lanes == (1, 1) and sc.ego_start_speed == 24.0
        idm = [a.params for a in sc.actors]
        assert {p["lane"] for p in idm} == {-1.0, 0.0, 1.0}
        assert all(
            22.0 <= p["v0"] <= 29.0 for p in idm
        )  # desired speeds; the IDM draws 0.9-1.0 of it at reset
        lead = next(p for p in idm if p["lane"] == 0.0)
        assert 40.0 <= lead["s0"] <= 55.0
        target = sorted(p["s0"] for p in idm if p["lane"] == 1.0)
        ahead, behind = [s for s in target if s > 0], [s for s in target if s <= 0]
        hole, v = min(ahead) - max(behind), next(p["v0"] for p in idm if p["lane"] == 1.0)
        need = (
            2 * (lat.d_follow0 + lat.headway_s * v) + 4.5
        )  # a following gap each side of the slotted ego, plus its car
        assert (
            hole >= need and 5.0 <= min(ahead) <= 20.0
        )  # one real gap; a car near the start makes the ego adjust
        spacing = np.diff(ahead + behind)
        assert (np.abs(spacing)[np.abs(spacing) < 100.0] >= 45.0).all() and (
            np.abs(spacing)[np.abs(spacing) < 100.0] <= 70.0
        ).all()


def test_litesim_lane_change_gap_default_has_no_stream():
    assert {a.id for a in make_scenario("lane_change_gap", 1).actors} == {1, 2}


def test_actor_behind_the_route_start_is_placed_behind_it():
    sc = make_scenario("lane_change_gap", 3)
    mgr = ActorManager(sc, sc.route, np.random.default_rng(0))
    follower = next(o for o in mgr.step(0.0, 0.0, EGO, 0.0) if o.id == 2)
    assert follower.x < -4.0  # it was clamped onto the start point before


def test_min_time_headway_uses_the_own_lane_car_ahead():
    n = 3
    tr = {
        "psi": np.zeros(n),
        "x": np.zeros(n),
        "y": np.zeros(n),
        "vx": np.full(n, 10.0),
        "ego_box": np.array([4.7, 1.9, 1.4]),
        "act1_x": np.array([40.0, 30.0, 35.0]),
        "act1_y": np.zeros(n),
        "act1_length": np.full(n, 4.5),
        "act2_x": np.full(n, 12.0),
        "act2_y": np.full(n, 3.5),
        "act2_length": np.full(n, 4.5),
    }  # fmt: skip  (act2 is in the next lane)
    assert min_time_headway(tr) == pytest.approx((30.0 - 1.4 - 4.6) / 10.0)
    assert min_time_headway({**tr, "act1_y": np.full(n, 5.0)}) is None


# --- site search on hand-built maps (the real one needs a server: the coordinates it finds are unverified) -----------


class _Lane:
    """A waypoint on a straight road along +x with three same-direction lanes (ids -3..-1), ending at x = 1000."""

    def __init__(self, fake, x, lane):
        self.transform = fake.Transform(fake.Location(x, 3.5 * lane, 0.0), fake.Rotation(yaw=0.0))
        self.x, self.lane_id, self.road_id, self.is_junction = x, lane, 1, False
        self.lane_type, self._fake = fake.LaneType.Driving, fake

    def _at(self, lane, x=None):
        ok = -3 <= lane <= -1
        return _Lane(self._fake, self.x if x is None else x, lane) if ok else None

    def get_left_lane(self):
        return self._at(self.lane_id + 1)

    def get_right_lane(self):
        return self._at(self.lane_id - 1)

    def next(self, distance):
        return [self._at(self.lane_id, self.x + distance)] if self.x + distance <= 1000.0 else []


def test_highway_site_is_the_middle_lane_of_a_straight_three_lane_road(fake_carla):
    lane = lambda x, k: _Lane(fake_carla, x, k)
    wmap = SimpleNamespace(
        name="T", generate_waypoints=lambda d: [lane(0.0, -3), lane(0.0, -2), lane(0.0, -1)]
    )
    (site,) = highway_sites(wmap)
    assert site["start"] == [0.0, -7.0, 0.0, 0.0] and site["goal"][0] == pytest.approx(700.0)
    assert resolve_site(None, wmap, "highway") == site
    short = SimpleNamespace(
        name="T", generate_waypoints=lambda d: [lane(500.0, -2)]
    )  # the road ends 500 m on
    with pytest.raises(LookupError, match="no highway site"):
        resolve_site(None, short, "highway")
    with pytest.raises(ValueError, match="unknown site"):
        resolve_site(None, wmap, "roundabout")


def _wp(fake, x, y, yaw, road, junction=False):
    wp = SimpleNamespace(
        transform=fake.Transform(fake.Location(x, y, 0.0), fake.Rotation(yaw=yaw)),
        road_id=road,
        is_junction=junction,
    )
    wp.previous = lambda d: [_wp(fake, x - d, y, yaw, road)]  # straight stem behind the entry
    wp.next = lambda d: [_wp(fake, x + d, y, yaw, road)]
    return wp


def test_left_turn_site_starts_so_the_exit_lane_lies_at_the_stream_line(fake_carla):
    enter = [_wp(fake_carla, 100.0, 0.0, 0.0, r, junction=True) for r in (1, 2, 3)]
    left_exit = _wp(
        fake_carla, 110.0, -20.0, -90.0, 2
    )  # 90 deg to the left, the exit lane 10 m past the entry
    right_exit = _wp(fake_carla, 110.0, 20.0, 90.0, 3)
    junction = SimpleNamespace(
        id=7,
        get_waypoints=lambda lane_type: [
            (enter[0], left_exit),
            (enter[1], right_exit),
            (enter[2], right_exit),
        ],
    )
    enter[0].get_junction = lambda: junction
    lights = []
    world = SimpleNamespace(get_traffic_lights_in_junction=lambda jid: lights)
    wmap = SimpleNamespace(name="T", get_topology=lambda: [(enter[0], None)])
    (site,) = left_turn_sites(world, wmap)
    assert site["start"][0] == pytest.approx(
        100.0 - (scenario_setup._STREAM_S - 10.0)
    )  # exit lane at s = 81.75
    assert site["goal"][1] == pytest.approx(-20.0)
    lights.append(object())
    assert not list(left_turn_sites(world, wmap))  # signalised: not used
    with pytest.raises(LookupError, match="no left_turn site"):
        resolve_site(world, wmap, "left_turn")


def test_site_route_is_resolved_at_reset(fake_carla, monkeypatch):
    found = {"start": [0.0, 0.0, 0.0, 0.0], "goal": [120.0, 0.0, 0.0]}
    monkeypatch.setattr("hybrid_av.sim.carla_backend.sim.resolve_site", lambda world, wmap, site: found)
    sc = _sc("lane_change_gap", 9970)
    assert "start" not in sc.carla_route
    sim = CarlaSim(CarlaSimConfig(sensors=None))
    try:
        sim.reset(sc)
        assert sim.route().length == pytest.approx(120.0, abs=1.0)
    finally:
        sim.close()
