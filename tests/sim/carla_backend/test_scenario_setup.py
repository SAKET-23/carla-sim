import math
import sys

import numpy as np
import pytest

from hybrid_av.planning.route import RouteBuilder
from hybrid_av.sim.base import FrictionZone, Scenario, ScriptedActor
from hybrid_av.sim.carla_backend.client import CarlaSimConfig, carla_session
from hybrid_av.sim.carla_backend.scenario_setup import (
    ActorDirector,
    FrictionController,
    FrictionNotApplied,
    build_route,
    route_lights,
)
from hybrid_av.types import EgoState, ObjectClass


def test_route_from_fake_planner(fake_carla):
    fake_carla.planner_trace = fake_carla.straight_trace(
        n=101, spacing=1.0, lane_width=3.5
    )  # CARLA x = 0 ... 100 m
    r = build_route(fake_carla.last_or_new_world().get_map(), [0, 0, 0, 0], [100, 0, 0])
    assert r.length == pytest.approx(100.0, abs=0.5) and r.lane_width[0] == 3.5
    assert r.speed_limit[0] == pytest.approx(8.33, abs=0.01)


def test_route_converts_to_library_frame_and_uses_speed_cache(fake_carla):
    trace = fake_carla.straight_trace(n=11)
    for i, (wp, _) in enumerate(trace):
        wp.transform.location.y = -float(i)  # CARLA y right: heading drifts to the library's left
    fake_carla.planner_trace = trace
    r = build_route(
        fake_carla.last_or_new_world().get_map(), [0, 0, 0, 0], [10, -10, 0], cache={"speed_limit": 11.0}
    )
    assert r.y[-1] > 0 and r.speed_limit[0] == pytest.approx(11.0)


def _lc_trace(fake_carla, jumps):
    """60 m straight trace; `jumps` = [(index, dy)]: from that index on y steps by dy, labelled a lane change at
    it and the point before (the planner's pair of labelled waypoints)."""
    from tests.fakes.carla_fake.agents.navigation.local_planner import RoadOption

    trace = fake_carla.straight_trace(n=60)
    for i, dy in jumps:
        for wp, _ in trace[i:]:
            wp.transform.location.y += dy
        trace[i - 1] = (trace[i - 1][0], RoadOption.CHANGELANELEFT)
        trace[i] = (trace[i][0], RoadOption.CHANGELANELEFT)
    return trace


def _wps(fake_carla, trace):
    from hybrid_av.sim.carla_backend.scenario_setup import trace_waypoints

    fake_carla.planner_trace = trace
    return trace_waypoints(fake_carla.last_or_new_world().get_map(), [0, 0, 0, 0], [59, 0, 0])


def test_route_smooths_lane_change_jump(fake_carla):
    trace = _lc_trace(fake_carla, [(30, 3.5)])
    wps = _wps(fake_carla, trace)
    pts = np.array([[w.transform.location.x, w.transform.location.y] for w in wps])
    assert wps[0] is trace[0][0] and wps[-1] is trace[-1][0]
    d = np.diff(pts, axis=0)
    # dropping leaves no intermediate points: the 3.5 m shift spreads over a ~21 m gap (slope 0.17), not a step
    assert np.max(np.abs(d[:, 1]) / d[:, 0]) < 0.25
    heading = np.degrees(np.arctan2(d[:, 1], d[:, 0]))
    assert np.max(np.abs(np.diff(heading))) < 15.0


def test_route_smooths_back_to_back_lane_changes(fake_carla):
    wps = _wps(fake_carla, _lc_trace(fake_carla, [(25, 3.5), (33, -3.5)]))
    pts = np.array([[w.transform.location.x, w.transform.location.y] for w in wps])
    assert np.max(np.abs(np.diff(pts[:, 1]) / np.diff(pts[:, 0]))) < 0.5


def test_route_without_lane_change_is_unchanged(fake_carla):
    trace = fake_carla.straight_trace(n=60)
    assert _wps(fake_carla, trace) == [w for w, _ in trace]


def test_missing_agents_message(monkeypatch, fake_carla):
    monkeypatch.setitem(sys.modules, "agents.navigation.global_route_planner", None)
    with pytest.raises(ImportError, match="PYTHONPATH"):
        build_route(fake_carla.last_or_new_world().get_map(), [0, 0, 0, 0], [10, 0, 0])


def test_route_lights_match_stop_waypoints_to_route(fake_carla):
    import carla

    trace = fake_carla.straight_trace(n=101)
    wps = [wp for wp, _ in trace]
    world = fake_carla.last_or_new_world()
    on_route, off_route = (
        world.spawn_actor(carla.ActorBlueprint("traffic.traffic_light"), carla.Transform()) for _ in range(2)
    )
    on_route.stop_waypoints = [carla.Waypoint(carla.Transform(carla.Location(40.2, 0.3, 0.0)))]
    off_route.stop_waypoints = [carla.Waypoint(carla.Transform(carla.Location(40.0, 50.0, 0.0)))]
    (found,) = route_lights(world, wps)
    assert found.light is on_route and found.stop_s == pytest.approx(40.0, abs=1.0)


def _friction(fake_carla, zones, tire_scale=0.3, x0=0.0):
    """A 3.5-friction ego at x0 on a straight 1 m-spaced route along +x, and its controller."""
    v = fake_carla.spawn_vehicle(tire_friction=3.5)
    v.transform.location.x = x0
    xs = np.arange(0.0, 200.0)
    actors = []
    fc = FrictionController(fake_carla.last_world, v, zones, tire_scale, np.c_[xs, 0 * xs], xs, actors)
    return v, fc, actors


def _drive(fake_carla, v, fc, x):
    v.transform.location.x = x
    fake_carla.last_world.tick()
    zone = fc.update(x)
    fc.verify()
    return zone


def _mu(v):
    return {round(w.tire_friction, 6) for w in v.get_physics_control().wheels}


def test_friction_zone_low_inside_base_outside_and_speed_unchanged(fake_carla):
    from tests.fakes.carla_fake import Vector3D

    v, fc, actors = _friction(fake_carla, [FrictionZone(50.0, 80.0, 0.35)], x0=10.0)
    v.velocity = Vector3D(13.2, 0.0, 0.0)
    (trigger,) = actors
    assert trigger.type_id == "static.trigger.friction"
    assert trigger.attributes["extent_x"] == "1500.0" and trigger.attributes["extent_y"] == "800.0"
    assert _drive(fake_carla, v, fc, 40.0) is None and _mu(v) == {3.5}
    assert _drive(fake_carla, v, fc, 55.0).mu == 0.35
    assert _mu(v) == {round(3.5 * 0.3, 6)} and v.get_velocity().x == 13.2
    for x in (60.0, 70.0, 75.0, 79.0):
        _drive(fake_carla, v, fc, x)  # verify() passes after the entry ticks
    assert _drive(fake_carla, v, fc, 95.0) is None and _mu(v) == {3.5} and v.get_velocity().x == 13.2


def test_friction_scale_defaults_to_zone_mu(fake_carla):
    v, fc, _ = _friction(fake_carla, [FrictionZone(20.0, 30.0, 0.35)], tire_scale=None)
    _drive(fake_carla, v, fc, 5.0)
    _drive(fake_carla, v, fc, 25.0)
    assert _mu(v) == {round(3.5 * 0.35, 6)}


def test_friction_zone_overlapping_the_spawn_point_raises(fake_carla):
    with pytest.raises(ValueError, match="spawn"):
        _friction(fake_carla, [FrictionZone(1.0, 30.0, 0.35)])


def test_friction_zone_overlapping_the_route_before_it_raises(fake_carla):
    v = fake_carla.spawn_vehicle(tire_friction=3.5)
    xs = np.arange(0.0, 100.0)
    xy = np.r_[np.c_[xs, 0 * xs], np.c_[xs[::-1], 0 * xs + 1.0]]  # a route that doubles back through the box
    with pytest.raises(ValueError, match="before it"):
        FrictionController(
            fake_carla.last_world, v, [FrictionZone(150.0, 190.0, 0.35)], 0.3, xy, np.arange(200.0), []
        )


def test_friction_zone_at_the_spawn_is_ignored_by_the_trigger(fake_carla):
    v = fake_carla.spawn_vehicle(tire_friction=3.5)
    trigger = fake_carla.last_world.spawn_actor(
        fake_carla.ActorBlueprint("static.trigger.friction"), fake_carla.Transform()
    )
    trigger.attributes.update(friction="1.0", extent_x="500", extent_y="500", extent_z="300")
    fake_carla.last_world.tick()
    assert _mu(v) == {3.5}


def test_friction_readback_mismatch_raises(fake_carla):
    v, fc, actors = _friction(fake_carla, [FrictionZone(20.0, 80.0, 0.35)])
    _drive(fake_carla, v, fc, 5.0)
    actors[0].destroy()  # the box never applies
    with pytest.raises(FrictionNotApplied):
        for x in (25.0, 26.0, 27.0, 28.0, 29.0, 30.0):
            _drive(fake_carla, v, fc, x)


def test_friction_controller_gives_the_ego_its_own_tyre_config_at_rest(fake_carla):
    # CARLA shares a TireConfig between vehicles until apply_physics_control duplicates it: a traffic car leaving the
    # box would reset the ego's grip (friction_drop, 2026-12-11). Applied once at construction, before the car moves.
    v = fake_carla.spawn_vehicle(tire_friction=3.5)
    calls = []
    orig = v.apply_physics_control
    v.apply_physics_control = lambda ph: (calls.append(ph), orig(ph))
    xs = np.arange(0.0, 200.0)
    FrictionController(fake_carla.last_world, v, [FrictionZone(50.0, 80.0, 0.35)], 0.3, np.c_[xs, 0 * xs], xs, [])
    assert len(calls) == 1 and [w.tire_friction for w in calls[0].wheels] == [3.5] * 4
    FrictionController(fake_carla.last_world, v, [], 0.3, np.c_[xs, 0 * xs], xs, [])
    assert len(calls) == 1  # no zone: nothing to isolate


def test_friction_check_skips_a_car_that_slid_out_of_the_box(fake_carla):
    # a car sliding wide leaves the box inside the zone's s-range: back on dry ground, which is not a failed box
    v, fc, _ = _friction(fake_carla, [FrictionZone(20.0, 80.0, 0.35)])
    for x in (5.0, 25.0, 26.0, 27.0, 28.0, 29.0):
        _drive(fake_carla, v, fc, x)
    v.transform.location.y = 12.0  # 12 m off the route, outside the 8 m half-width
    assert _drive(fake_carla, v, fc, 31.0) is None and _mu(v) == {3.5}


EGO = EgoState(0.0, 1.0, 2.0, 0.0, 5.0, 0.0, 0.0)


# --- ActorDirector --------------------------------------------------------------------------------------------


def _scenario(*actors, junction_s=()):
    return Scenario("t", 0, None, None, (), 1.0, tuple(actors), (), junction_s, 60.0, 0.0)


def _director(fake_carla, *actors, junction_s=()):
    s = carla_session(CarlaSimConfig())
    session = s.__enter__()
    director = ActorDirector(
        session.world,
        session.tm,
        _scenario(*actors, junction_s=junction_s),
        RouteBuilder.straight(300.0, 11.0),
        np.random.default_rng(0),
        actors=session.actors,
    )
    return session, director


def test_director_spawns_lead_parked_and_pedestrian(fake_carla):
    lead = ScriptedActor(1, ObjectClass.CAR, "lead", {"s0": 30.0, "v_cruise": 8.0, "brake_t": -1.0, "brake_to": 0.0, "brake_decel": 3.0})  # fmt: skip
    parked = ScriptedActor(
        2, ObjectClass.CAR, "parked", {"s": 50.0, "lateral": 3.0, "length": 4.5, "width": 1.9}
    )
    ped = ScriptedActor(3, ObjectClass.PEDESTRIAN, "pedestrian_crossing", {"s": 100.0, "trigger_dist": 30.0, "speed": 1.4, "side": 1.0})  # fmt: skip
    session, director = _director(fake_carla, lead, parked, ped)
    lead_v, parked_v, walker = director.spawn(EGO)
    assert lead_v.get_transform().location.x == pytest.approx(30.0) and lead_v.autopilot is True
    assert fake_carla.last_tm.desired_speed == pytest.approx(8.0 * 3.6)
    assert parked_v.get_transform().location.y == pytest.approx(-3.0)  # library +3 m left = CARLA y -3
    assert walker.type_id.startswith("walker.") and set(director.actors) == {lead_v, parked_v, walker}
    assert director.actors is session.actors


def test_director_pedestrian_walks_when_triggered(fake_carla):
    ped = ScriptedActor(3, ObjectClass.PEDESTRIAN, "pedestrian_crossing", {"s": 100.0, "trigger_dist": 30.0, "speed": 1.4, "side": 1.0})  # fmt: skip
    _, director = _director(fake_carla, ped)
    (walker,) = director.spawn(EGO)
    director.tick(0.05, 10.0, EGO)
    assert not hasattr(walker, "control") or walker.control.speed == 0.0
    director.tick(0.10, 80.0, EGO)  # within trigger_dist
    assert walker.control.speed == pytest.approx(1.4)
    d = walker.control.direction  # side +1 walks towards library -y = CARLA +y
    assert d.x == pytest.approx(0.0, abs=1e-9) and d.y == pytest.approx(1.0)


def test_director_lead_braking_via_traffic_manager(fake_carla):
    lead = ScriptedActor(1, ObjectClass.CAR, "lead", {"s0": 30.0, "v_cruise": 8.0, "brake_t": 2.0, "brake_to": 2.0, "brake_decel": 3.0, "brake_hold": 4.0})  # fmt: skip
    _, director = _director(fake_carla, lead)
    director.spawn(EGO)
    director.tick(1.0, 0.0, EGO)
    assert fake_carla.last_tm.desired_speed == pytest.approx(8.0 * 3.6)
    director.tick(2.1, 0.0, EGO)
    assert fake_carla.last_tm.desired_speed == pytest.approx(2.0 * 3.6)
    director.tick(8.5, 0.0, EGO)  # hold (reached at t = 4 s, 4 s long) is over: back to cruise
    assert fake_carla.last_tm.desired_speed == pytest.approx(8.0 * 3.6)


def test_director_cross_stream_is_driven_every_tick_and_destroyed_after_passing(fake_carla):
    stream = ScriptedActor(1, ObjectClass.CAR, "cross_stream", {"junction_index": 0, "direction": 1.0, "speed": 10.0, "gap_mean": 3.0, "gap_min": 2.5, "path_offset": 3.0})  # fmt: skip
    session, director = _director(fake_carla, stream, junction_s=((100.0, 110.0),))
    director.spawn(EGO)
    seen: set[int] = set()
    for k in range(1, 400):
        director.tick(0.05 * k, 0.0, EGO)
        for v in session.actors:
            seen.add(v.id)
            vel = v.target_velocity  # re-applied every tick, no autopilot
            assert math.hypot(vel.x, vel.y) == pytest.approx(10.0)
    assert seen
    assert len(session.actors) < len(seen)  # some passed the junction and were destroyed
    assert all(not hasattr(v, "autopilot") for v in session.actors)


def _xs_trace(fake_carla, xs):
    trace = fake_carla.straight_trace(n=len(xs))
    for (wp, _), x in zip(trace, xs, strict=True):
        wp.transform.location.x = float(x)
    return trace


def test_route_drops_planner_waypoints_that_step_backwards(fake_carla):
    # IC-17: the planner's first waypoint (x=5) is followed by ones behind it (3, 4) before the route moves on;
    # kept as is, the polyline reverses and the heading jumps by pi
    fake_carla.planner_trace = _xs_trace(fake_carla, [5, 3, 4, 5, 6, 7, 8, 9, 10])
    r = build_route(fake_carla.last_or_new_world().get_map(), [5, 0, 0, 0], [10, 0, 0])
    assert np.max(np.abs(np.diff(r.psi))) < 0.3
    assert r.length == pytest.approx(5.0, abs=0.5) and r.x[0] == pytest.approx(5.0)


def test_route_rejects_a_start_far_from_the_first_waypoint(fake_carla):
    # IC-37: the planner snapped to a road 9 m (> snap 5 + lane 3.5) from the spawn pose, so the ego never saw the route
    fake_carla.planner_trace = _xs_trace(fake_carla, [9, 10, 11, 12])
    with pytest.raises(ValueError, match="start"):
        build_route(fake_carla.last_or_new_world().get_map(), [0, 0, 0, 0], [12, 0, 0])


def test_start_within_one_lane_width_snaps_to_the_first_waypoint(fake_carla):
    from hybrid_av.sim.carla_backend.scenario_setup import snap_start, trace_waypoints

    fake_carla.planner_trace = _xs_trace(fake_carla, [7, 8, 9, 10])  # 7 m: past the snap, inside snap + lane
    wps = trace_waypoints(fake_carla.last_or_new_world().get_map(), [0, 0, 0, 0], [10, 0, 0])
    assert snap_start([0, 0, 0, 0], wps)[:2] == [7.0, 0.0]
    assert snap_start([4, 0, 0, 0], wps) == [4, 0, 0, 0]  # within the snap: unchanged


_LEAD = {"s0": 30.0, "v_cruise": 8.0, "brake_t": -1.0, "brake_to": 0.0, "brake_decel": 3.0}
_PARKED = {"s": 50.0, "lateral": 3.0, "length": 4.5, "width": 1.9}


def test_spawn_retries_with_the_actor_lifted(fake_carla):
    session, director = _director(fake_carla, ScriptedActor(2, ObjectClass.CAR, "parked", _PARKED))
    session.world.spawn_failures = 2
    (car,) = director.spawn(EGO)
    z = [t.location.z for t in session.world.try_spawn_poses]
    assert z[1] - z[0] == pytest.approx(0.5) and z[2] - z[0] == pytest.approx(1.0)
    assert car.get_transform().location.z == z[2] and director.skipped == []


def test_parked_is_skipped_with_a_warning_after_three_failures(fake_carla):
    session, director = _director(fake_carla, ScriptedActor(2, ObjectClass.CAR, "parked", _PARKED))
    session.world.spawn_failures = 3
    with pytest.warns(UserWarning, match="2"):
        assert director.spawn(EGO) == []
    assert director.skipped == [2] and len(session.world.try_spawn_poses) == 3


def test_lead_raises_naming_id_and_pose_after_three_failures(fake_carla):
    session, director = _director(fake_carla, ScriptedActor(1, ObjectClass.CAR, "lead", _LEAD))
    session.world.spawn_failures = 3
    with pytest.raises(RuntimeError, match=r"lead actor 1 .*30\.0"):
        director.spawn(EGO)


def test_carla_director_receives_ego(fake_carla):
    ped = ScriptedActor(3, ObjectClass.PEDESTRIAN, "pedestrian_crossing", {"s": 100.0, "trigger_dist": 30.0, "speed": 1.4, "side": 1.0})  # fmt: skip
    _, director = _director(fake_carla, ped)
    seen = []
    real = director._mgr.step
    director._mgr.step = lambda t, dt, ego, s: seen.append(ego) or real(t, dt, ego, s)
    director.spawn(EGO)
    later = EgoState(0.1, 9.0, 0.0, 0.0, 6.0, 0.0, 0.0)
    director.tick(0.1, 9.0, later)
    assert seen == [EGO, later]  # the real ego state, not a zero state


def test_director_lead_braking_is_enforced_by_velocity(fake_carla):
    lead = ScriptedActor(1, ObjectClass.CAR, "lead", {"s0": 30.0, "v_cruise": 8.0, "brake_t": 0.0, "brake_to": 0.0, "brake_decel": 6.0})  # fmt: skip
    _, director = _director(fake_carla, lead)
    (car,) = director.spawn(EGO)
    for k in range(1, 11):
        director.tick(0.05 * k, 0.0, EGO)
    vel = car.target_velocity  # 6 m/s^2 for 0.5 s from 8 m/s
    assert math.hypot(vel.x, vel.y) == pytest.approx(8.0 - 6.0 * 0.5, abs=0.1)


def test_director_cut_in_is_velocity_driven_with_lateral_component(fake_carla):
    cutter = ScriptedActor(7, ObjectClass.CAR, "cut_in", {"s0": 20.0, "v": 10.0, "lane": 1.0, "t_cut": 0.0, "t_lc": 2.0})  # fmt: skip
    _, director = _director(fake_carla, cutter)
    (car,) = director.spawn(EGO)
    for k in range(1, 21):
        director.tick(0.05 * k, 0.0, EGO)
    vel = car.target_velocity  # library lateral speed -1.75 m/s (right) = CARLA +y after the flip
    assert vel.x == pytest.approx(10.0) and vel.y == pytest.approx(1.75)


def test_via_legs_concatenate_without_duplicates_and_without_via_unchanged(fake_carla):
    from hybrid_av.sim.carla_backend.scenario_setup import trace_waypoints

    wmap = fake_carla.last_or_new_world().get_map()
    xs = lambda w: [round(p.transform.location.x, 3) for p in w]
    plain = trace_waypoints(wmap, [0, 0, 0, 0], [250, 0, 0])
    via = trace_waypoints(wmap, [0, 0, 0, 0], [250, 0, 0], via=[[100, 0, 0]])
    assert xs(via) == xs(plain)  # collinear legs: the joint repeat is dropped, nothing else changes
    assert len(set(xs(via))) == len(via) and via[-1].transform.location.x == 250
    legs = []
    planner = type("P", (), {"trace_route": lambda self, a, b: legs.append((a.x, b.x)) or []})()
    with pytest.raises(TypeError):  # the stub traces nothing; only the leg sequence matters
        trace_waypoints(wmap, [0, 0, 0, 0], [0, 0, 0], planner=planner, via=[[100, 0, 0], [100, 100, 0]])
    assert legs == [(0, 100), (100, 100), (100, 0)]
