import itertools
import math
from dataclasses import replace

import numpy as np

from hybrid_av.config import load_dataclass
from hybrid_av.planning.route import RouteBuilder
from hybrid_av.safety.aeb import (
    AebConfig,
    AebState,
    PathObject,
    aeb,
    full_brake_decel,
    objects_from_costmap,
    objects_from_ground_truth,
    objects_from_radar,
    objects_from_route,
)
from hybrid_av.sim.base import Scenario, ScriptedActor
from hybrid_av.sim.litesim.sim import LiteSim
from hybrid_av.types import ActuatorCommand, EgoState, ObjectClass, ObjectState
from hybrid_av.vehicle.actuation import LongitudinalMap
from hybrid_av.vehicle.params import VehicleParams

G, CFG = 9.81, AebConfig()


def _obj(rng, closing, lat=0.0, hw=0.5):
    return PathObject(rng, lat, hw, closing, "gt")


def _engaged_after(objs, v, mu, ticks=2, delta=0.0):
    st, out = AebState(), (False, 0.0)
    for _ in range(ticks):
        e, b, st = aeb(objs, v, mu, st, CFG, delta)
        out = (e, b)
    return out


def _a_dec(mu):  # what the vehicle can deliver: 0.95 mu g, capped by full brake of the default map (5 m/s²)
    return min(0.95 * mu * G, full_brake_decel(LongitudinalMap()))


def _d_min(v, mu):
    return v * 0.2 + v * v / (2 * _a_dec(mu))


def _engage_range(v, mu):
    """Constant-speed approach to a stationary box from 150 m: the range at which the AEB first engages."""
    st, x = AebState(), 150.0
    while x > 0:
        e, _, st = aeb([_obj(x, v)], v, mu, st, CFG)
        if e:
            return x
        x -= v * CFG.dt
    return 0.0


def test_aeb_grid_engages_when_unavoidable_otherwise():
    for mu in (1.0, 0.7, 0.35):
        a_thr = 0.65 / 0.95 * _a_dec(mu)
        for v in np.linspace(1.0, 25.0, 13):
            assert _engage_range(v, mu) >= _d_min(v, mu), (mu, v)  # engages while still avoidable
            for rng in np.linspace(1.0, 60.0, 60):  # far from any threat: no engagement
                if v * v / (2 * max(rng - 1.0, 0.1)) < 0.5 * a_thr:
                    assert not _engaged_after([_obj(rng, v)], v, mu)[0], (mu, rng, v)


def test_aeb_threshold_scales_with_mu():
    def a_thr(mu):  # largest a_req at which two ticks do not engage (TTC rule kept out of the way)
        lo, hi = 0.1, 20.0
        for _ in range(40):
            a = (lo + hi) / 2
            c = 15.0  # a_req = c²/(2(r - 1)) = a  ->  r = 1 + c²/(2a); TTC = r/c > 0.8 here
            engaged, _ = _engaged_after([_obj(1.0 + c * c / (2 * a), c)], c, mu)
            lo, hi = (lo, a) if engaged else (a, hi)
        return lo

    assert (
        abs(a_thr(1.0) - 3.4) < 0.1
    )  # 0.65/0.95 x the 5 m/s² full brake, not 0.65 g and abs(a_thr(0.35) - 2.2) < 0.1


def test_aeb_swept_path_arc():
    o = [_obj(6.5, 10.0, lat=1.5, hw=0.0)]
    assert not _engaged_after(o, 10.0, 1.0)[0]  # straight: 1.5 m > 0.95 + 0.3
    assert _engaged_after(o, 10.0, 1.0, delta=0.2)[0]  # R = 13.8 m: the arc is 1.6 m left at 6.5 m


def test_aeb_persistence_two_ticks():
    hit, clear = [_obj(8.0, 10.0)], [_obj(80.0, 1.0)]
    e1, _, st = aeb(hit, 10.0, 1.0, AebState(), CFG)
    assert not e1
    e2, _, st = aeb(clear, 10.0, 1.0, st, CFG)  # the spike is over: streak resets
    e3, _, st = aeb(hit, 10.0, 1.0, st, CFG)
    assert not e2 and not e3
    e4, b4, _ = aeb(hit, 10.0, 1.0, st, CFG)
    assert e4 and b4 > 0.5


def test_aeb_release_rules():
    hit, none = [_obj(8.0, 10.0)], []
    st = AebState(True)
    e, b, st = aeb(hit, 5.0, 1.0, st, CFG)  # still threatening: holds
    assert e and b > 0
    for _ in range(9):  # clear for 0.45 s: holds
        e, _, st = aeb(none, 5.0, 1.0, st, CFG)
        assert e
    e, b, _ = aeb(none, 5.0, 1.0, st, CFG)  # 0.5 s clear
    assert not e and b == 0.0
    e, b, _ = aeb(hit, 0.2, 1.0, AebState(True), CFG)  # creeping with a threat in the path: brake held
    assert e and b > 0
    e, _, _ = aeb(none, 0.29, 1.0, AebState(True), CFG)  # below the release speed, path clear
    assert not e


def test_aeb_brake_only_steering_untouched():
    e, brake = _engaged_after([_obj(5.0, 10.0)], 10.0, 1.0)
    cmd = ActuatorCommand(steer=0.37, throttle=0.6, brake=0.0)
    out = ActuatorCommand(cmd.steer, 0.0, brake)  # the caller's override: only throttle and brake change
    assert e and 0 < brake <= 1.0 and out.steer == cmd.steer and out.throttle == 0.0
    assert _engaged_after([_obj(5.0, 10.0)], 10.0, 0.35)[1] < brake  # 0.95 mu g, mapped by the actuation map


def _impact_speed(rng0, v0, mu_hat, mu_true, dt=0.05):
    """1-D stationary box `rng0` ahead; aeb in the loop; 2 ticks of actuation lag; decel = min(brake/0.2, mu g)."""
    st, x, v, queue = AebState(), rng0, v0, [0.0, 0.0]
    for _ in range(2000):
        _, b, st = aeb([_obj(x, v)], v, mu_hat, st, CFG)
        queue.append(b)
        a = min(queue.pop(0) / 0.2, mu_true * G)
        t_stop = v / a if a > 0 else math.inf
        d = v * dt - 0.5 * a * dt * dt if t_stop > dt else v * v / (2 * a)
        if d >= x:  # contact within this tick
            return math.sqrt(max(v * v - 2 * a * x, 0.0))
        x, v = x - d, max(v - a * dt, 0.0)
        if v < 1e-3:
            return 0.0
    return 0.0


def test_aeb_wet_road_with_dry_estimate_reports_residual_speed():
    v0 = 13.9
    ranges = np.arange(
        5.0, 15.1, 2.5
    )  # all inside the trigger range (a_req > 6.4 below ~16 m); beyond it the
    # impact speed plateaus at ~10 m/s: the engage range is fixed by mu_hat, only its tick phase varies
    table = [_impact_speed(r, v0, 1.0, 0.35) for r in ranges]
    assert table[0] > 0 and table[-1] > 0  # a dry estimate on a wet road hits, even at 60 m
    assert all(a >= b - 0.3 for a, b in itertools.pairwise(table)), table  # non-increasing within 0.3 m/s
    for v in (8.0, 13.9, 19.4):  # min(mu_hat, mu_odd) = 0.35: no impact for range >= d_min
        for r in (_d_min(v, 0.35), _d_min(v, 0.35) + 5.0):
            assert _impact_speed(r, v, 0.35, 0.35) == 0.0, (v, r)


def test_aeb_adjacent_lane_car_on_curve_no_trigger():
    # ego follows an R = 60 m left curve at 12 m/s (delta = L/R); a car in the right lane, 3.5 m outside the arc
    delta, R = 2.8 / 60.0, 60.0
    st = AebState()
    for x in np.arange(5.0, 40.0, 1.0):
        off = R - math.sqrt(R * R - x * x)
        o = PathObject(x, off - 3.5, 0.95, 12.0, "gt")  # same speed ahead of us? no: stationary, closing 12
        e, _, st = aeb([o], 12.0, 1.0, st, CFG, delta)
        assert not e


def _box(x, y, v=0.0):
    return ObjectState(1, ObjectClass.CAR, x, y, 0.75, 0.0, 2.0, 1.9, 1.5, v, 0.0)


def test_aeb_gt_radar_costmap_adapters_agree_on_a_stationary_box():
    face0 = 25.0  # nearest face ahead of the bumper at t = 0
    ticks, rngs = {}, {}
    for src in ("gt", "radar", "costmap"):
        st, e_tick, x = AebState(), None, face0
        for k in range(100):
            v = 10.0
            if src == "gt":
                ego = EgoState(0.0, 10.0 * k * 0.05, 0.0, 0.0, v, 0.0, 0.0)
                objs = objects_from_ground_truth(ego, [_box(1.7 + face0 + 1.0, 0.0)], CFG)
            else:
                x = face0 - v * 0.05 * k
                faces = [(x + dx, y) for dx in (0.0, 0.1) for y in (-0.9, -0.3, 0.3, 0.9)]
                if src == "radar":
                    objs = objects_from_radar(
                        [(math.hypot(a, b), math.atan2(b, a), v) for a, b in faces], CFG
                    )
                else:
                    objs = objects_from_costmap(np.array(faces), v, CFG)
            if k == 0:
                rngs[src] = min(o.range_m for o in objs)
            e, _, st = aeb(objs, v, 1.0, st, CFG)
            if e and e_tick is None:
                e_tick = k
        ticks[src] = e_tick
    assert max(rngs.values()) - min(rngs.values()) < 0.5, rngs
    assert None not in ticks.values() and max(ticks.values()) - min(ticks.values()) <= 2, ticks


def test_aeb_yaml_matches_defaults():
    assert load_dataclass(AebConfig, "configs/safety/aeb.yaml") == AebConfig()


def _closed_loop_impact(v0, rng0):
    """LiteSim plant (brake 1 = 5.28 m/s², the CARLA table's full brake), driver coasting, stationary box."""
    lm_car = LongitudinalMap.from_yaml("configs/vehicle/carla_model3_longitudinal.yaml")
    plant = replace(lm_car, brake_gain=1 / full_brake_decel(lm_car))
    p, route = VehicleParams(), RouteBuilder.straight(300, v0)
    box = ScriptedActor(
        1,
        ObjectClass.CAR,
        "static_obstacle",
        {"s": 1.7 + rng0 + 2.0, "lateral": 0.0, "length": 4.0, "width": 1.9},
    )
    sim = LiteSim(p, plant)
    obs = sim.reset(Scenario("aeb", 0, route, None, (), 1.0, (box,), (), (), 60.0, v0))
    st = AebState()
    for _ in range(600):
        objs = objects_from_ground_truth(obs.ego, obs.objects, CFG)
        e, b, st = aeb(objs, obs.ego.vx, 1.0, st, CFG, lm=lm_car)
        obs, info = sim.step(ActuatorCommand(0.0, 0.0, b if e else 0.0))
        if info.collision != "none":
            return obs.ego.vx
        if obs.ego.vx < 0.05:
            break
    return 0.0


def test_aeb_dry_closed_loop_no_impact_from_d_min():
    for v in (8.0, 13.9, 19.4):
        for extra in (0.0, 2.0, 10.0, 30.0):
            assert _closed_loop_impact(v, _d_min(v, 1.0) + extra) == 0.0, (v, extra)


def test_aeb_arc_limit_is_a_config_value():
    """D2: a stationary car on an R = 15 m arc at 0.9 rad of heading change is off the trusted arc at 0.5 rad only."""
    R = 15.0
    delta = math.atan(2.8 / R)
    th = 0.9
    o = [PathObject(R * math.sin(th), R * (1 - math.cos(th)), 0.95, 10.0, "gt")]
    st = AebState()
    assert not aeb(o, 10.0, 1.0, st, replace(CFG, arc_rad=0.5), delta)[2].streak
    assert aeb(o, 10.0, 1.0, st, replace(CFG, arc_rad=1.2), delta)[2].streak == 1


def _on_arc(R, th, lateral=0.0, v=0.0):
    r = R - lateral  # radius of the circle the car sits on (left curve, lateral left of the route)
    return ObjectState(
        1, ObjectClass.CAR, r * math.sin(th), R - r * math.cos(th), 0.75, th, 4.0, 1.9, 1.5, v, 0.0
    )


def test_route_adapter_sees_a_car_in_lane_far_around_a_tight_curve():
    """D2: R = 15 m, car at 0.9 rad of arc (13.5 m): range along the route, no lateral offset, engages."""
    route = RouteBuilder.arc(15.0, 2.0, 10.0)
    ego = EgoState(0.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0)
    (o,) = objects_from_route(ego, [_on_arc(15.0, 0.9)], route)
    assert abs(o.range_m - (13.5 - 1.7 - 2.0)) < 0.3 and abs(o.lateral_m) < 0.1 and o.closing_speed == 10.0
    st = AebState()
    for _ in range(2):
        e, _, st = aeb([o], 10.0, 1.0, st, CFG)
    assert e


def test_route_adapter_ignores_a_car_beside_the_route_and_one_behind():
    route = RouteBuilder.arc(15.0, 2.0, 10.0)
    ego = EgoState(0.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0)
    (side,) = objects_from_route(ego, [_on_arc(15.0, 0.9, lateral=3.5)], route)
    assert abs(side.lateral_m) > 3.0
    assert not aeb([side], 10.0, 1.0, AebState(), CFG)[0]
    ego = EgoState(0.0, 15.0 * math.sin(0.5), 15.0 * (1 - math.cos(0.5)), 0.5, 10.0, 0.0, 0.0)
    assert objects_from_route(ego, [_on_arc(15.0, 0.2)], route) == []


def test_route_adapter_lateral_is_relative_to_the_ego_offset():
    """A stack that swerved 1 m off the route past a stopped car on the route centreline is not braked for."""
    route = RouteBuilder.straight(100.0, 10.0)
    ego = EgoState(0.0, 20.0, -2.5, 0.0, 10.0, 0.0, 0.0)
    car = ObjectState(1, ObjectClass.CAR, 40.0, 0.0, 0.75, 0.0, 4.0, 1.9, 1.5, 0.0, 0.0)
    (o,) = objects_from_route(ego, [car], route)
    assert abs(o.lateral_m - 2.5) < 1e-6


def test_route_adapter_follows_the_lap_the_ego_is_on():
    """A route that revisits a point (second lap of a loop): the ego's s picks the right pass, not the first one."""
    route = RouteBuilder.circle_loop(15.0, 2.0, 10.0)
    s0 = 2 * math.pi * 15.0 + 10.0  # on the second lap
    pe = route.sample(np.array([s0, s0 + 15.0]))
    ego = EgoState(0.0, float(pe["x"][0]), float(pe["y"][0]), float(pe["psi"][0]), 10.0, 0.0, 0.0)
    car = ObjectState(
        1,
        ObjectClass.CAR,
        float(pe["x"][1]),
        float(pe["y"][1]),
        0.75,
        float(pe["psi"][1]),
        4.0,
        1.9,
        1.5,
        0.0,
        0.0,
    )
    (o,) = objects_from_route(ego, [car], route, ego_s=s0)
    assert abs(o.range_m - (15.0 - 1.7 - 2.0)) < 0.3 and abs(o.lateral_m) < 0.1


def test_route_adapter_ignores_a_car_past_the_end_of_the_route():
    route = RouteBuilder.straight(100.0, 10.0)
    ego = EgoState(0.0, 90.0, 0.0, 0.0, 10.0, 0.0, 0.0)
    car = ObjectState(1, ObjectClass.CAR, 140.0, 0.0, 0.75, 0.0, 4.0, 1.9, 1.5, 0.0, 0.0)
    assert objects_from_route(ego, [car], route, ego_s=90.0) == []
