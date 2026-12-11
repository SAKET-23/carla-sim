"""Route, traffic lights, friction zones and scripted actors for CarlaSim (simulation-backends.md §2, scenarios.md §3-4).

`carla` is imported lazily; the CARLA `agents` package comes from `$CARLA_ROOT/PythonAPI/carla` on PYTHONPATH.
"""

import itertools
import math
import warnings
from dataclasses import dataclass

import numpy as np

from hybrid_av.planning.route import Route, RouteBuilder
from hybrid_av.sim.base import FrictionZone, Scenario
from hybrid_av.sim.carla_backend import convert
from hybrid_av.sim.litesim.actors import ActorManager
from hybrid_av.types import EgoState, ObjectClass

_DEFAULT_SPEED_LIMIT = 30.0 / 3.6  # m/s, town default when the route cache has no limits
_STOP_MATCH = 1.5  # m, a light's stop waypoint must lie this close to a route waypoint of the same lane
_START_SNAP = 5.0  # m, the planner's first waypoint must lie this close to the start pose (plus one lane width: see snap_start)
_CROSS_ID = 1000  # ActorManager numbers cross-stream vehicles 1000 * actor_id + n
_GROUND_CLEARANCE = 0.5  # m, spawn height above the road so a vehicle does not clip into it
_BLUEPRINT = {
    ObjectClass.CAR: "vehicle.audi.tt",
    ObjectClass.TRUCK: "vehicle.carlamotors.carlacola",
    ObjectClass.CYCLIST: "vehicle.diamondback.century",
    ObjectClass.PEDESTRIAN: "walker.pedestrian.0001",
}
_CONE = "static.prop.constructioncone"  # unverified in 0.9.16 (X7 B1 step 2 checks the real library)
_FRICTION_TRIGGER = "static.trigger.friction"
_CAR_HALF_LENGTH = 2.5  # m, ego bumper reach past its centre
_VERIFY_TICKS = 5


class FrictionNotApplied(RuntimeError):
    def __init__(self, expected, got):
        super().__init__(f"tire_friction read-back {got} differs from the applied {expected}")
        self.expected, self.got = expected, got


# --- route ----------------------------------------------------------------------------------------------------


LC_HALF_WINDOW_M = 10.0  # m dropped on each side of a lane-change label (ECC-13)
ROUTE_RESOLUTION = (
    1.0  # planner sampling (m) the simulator uses; scripts/pick_routes.py must validate with the same
)


def trace_waypoints(
    world_map, start, goal, resolution: float = ROUTE_RESOLUTION, planner=None, via=()
) -> list:
    """GlobalRoutePlanner waypoints from start [x, y, z, yaw] to goal [x, y, z] (CARLA coordinates), through the
    optional `via` [x, y, z] points in order (each leg planned separately, then smoothed as one route)."""
    import carla

    try:
        from agents.navigation.global_route_planner import GlobalRoutePlanner
        from agents.navigation.local_planner import RoadOption
    except ImportError as e:
        raise ImportError(
            "CARLA PythonAPI agents not on PYTHONPATH: set PYTHONPATH=$CARLA_ROOT/PythonAPI/carla"
        ) from e
    planner = planner or GlobalRoutePlanner(world_map, resolution)
    stops = [start, *via, goal]
    # the joint waypoint repeats (leg end = next leg start); the IC-17 forward test below drops the repeat
    trace = [
        t
        for a, b in itertools.pairwise(stops)
        for t in planner.trace_route(carla.Location(*a[:3]), carla.Location(*b[:3]))
    ]
    kept = []  # (waypoint, is_lane_change_label)
    for wp, option in trace:
        loc, fwd = wp.transform.location, math.radians(wp.transform.rotation.yaw)
        if kept:
            # IC-17: drop waypoints the planner emits behind the last kept one (waypoint-forward test); they would
            # make the polyline double back and the heading jump by pi
            prev = kept[-1][0].transform.location
            if (loc.x - prev.x) * math.cos(fwd) + (loc.y - prev.y) * math.sin(fwd) <= 0.0:
                continue
        kept.append((wp, option in (RoadOption.CHANGELANELEFT, RoadOption.CHANGELANERIGHT)))
    # ECC-13: the planner emits a lane change as an instant lateral jump of one lane width; smooth it by dropping
    # the waypoints within LC_HALF_WINDOW_M before and after each labelled run (a 2x10 m diagonal), never the ends
    xy = np.array([[w.transform.location.x, w.transform.location.y] for w, _ in kept])
    s_arc = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))])
    drop = np.zeros(len(kept), bool)
    for i, (_, lc) in enumerate(kept):
        if lc:
            drop |= np.abs(s_arc - s_arc[i]) < LC_HALF_WINDOW_M
    drop[0] = drop[-1] = False
    wps = [w for (w, _), d in zip(kept, drop, strict=True) if not d]
    # IC-37: the ego spawns at `start` (or at the first waypoint, see snap_start); a route that begins on another
    # road is never reached. One lane width more is allowed: the planner may start in the neighbouring lane.
    d = math.dist(start[:2], (wps[0].transform.location.x, wps[0].transform.location.y))
    if d > _START_SNAP + wps[0].lane_width:
        raise ValueError(
            f"route starts {d:.1f} m from the start pose {list(start[:3])}: choose another start"
        )
    return wps


def snap_start(start, wps) -> list:
    """`start` if the route begins within _START_SNAP of it, else the first waypoint's pose [x, y, z, yaw]:
    the ego must spawn ON its route."""
    t = wps[0].transform
    if math.dist(start[:2], (t.location.x, t.location.y)) <= _START_SNAP:
        return list(start)
    return [t.location.x, t.location.y, t.location.z, t.rotation.yaw]


def spawn_point_route(world_map, seed: int, length=(300.0, 600.0)) -> dict:
    """Fallback carla_route: spawn point 0 to a spawn point whose route is within `length` m,
    the seed picking among those candidates (deterministic)."""
    from agents.navigation.global_route_planner import GlobalRoutePlanner

    spawns = world_map.get_spawn_points()
    start = spawns[0]
    planner = GlobalRoutePlanner(world_map, 1.0)
    candidates = []
    for sp in spawns[1:]:
        goal = [sp.location.x, sp.location.y, sp.location.z]
        try:
            wps = trace_waypoints(
                world_map, [start.location.x, start.location.y, start.location.z], goal, planner=planner
            )
        except ValueError:  # start snap
            continue
        if length[0] <= chord_s(wps)[-1] <= length[1]:
            candidates.append(goal)
    if not candidates:
        raise LookupError(
            f"no spawn point {length[0]:.0f}-{length[1]:.0f} m from spawn point 0 on {world_map.name}"
        )
    s = start.location
    return {
        "town": world_map.name.split("/")[-1],
        "start": [s.x, s.y, s.z, start.rotation.yaw],
        "goal": candidates[seed % len(candidates)],
    }


def chord_s(wps) -> np.ndarray:
    """Arc length along the waypoints, library frame (equals Route.s up to resampling)."""
    xy = np.array([convert.loc_to_lib(w.transform.location.x, w.transform.location.y, 0.0)[:2] for w in wps])
    return np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(xy, axis=0).T))])


def junction_entries(scenario_junction_s, wp_is_junction, wp_s) -> list[float]:
    """Route s of each junction entry the planner should yield at. The scenario places its cross traffic at its own
    `junction_s` (shared with LiteSim), so those are the entries; the map's is_junction boxes (Town03 puts one ~10 m
    past the stream's crossing) are only the fallback for scenarios without junctions."""
    if scenario_junction_s:
        return [float(e) for e, _ in scenario_junction_s]
    return [
        float(wp_s[i]) for i, j in enumerate(wp_is_junction) if j and (i == 0 or not wp_is_junction[i - 1])
    ]


def route_from_waypoints(wps, cache: dict | None = None) -> Route:
    # drop repeated points (the planner can emit zero-length steps); keep the lane width of the kept ones
    xy, lane_width = [], []
    for w in wps:
        p = convert.loc_to_lib(w.transform.location.x, w.transform.location.y, 0.0)[:2]
        if not xy or math.dist(p, xy[-1]) > 1e-3:
            xy.append(p)
            lane_width.append(w.lane_width)
    # ECC-14: speed limits come from the per-route cache (m/s, scalar or one per waypoint); town default otherwise
    limit = (cache or {}).get("speed_limit", _DEFAULT_SPEED_LIMIT)
    return RouteBuilder.from_waypoints(np.array(xy), limit, np.array(lane_width))


def build_route(world_map, start, goal, resolution: float = 1.0, cache: dict | None = None) -> Route:
    return route_from_waypoints(trace_waypoints(world_map, start, goal, resolution), cache)


@dataclass(frozen=True)
class LightOnRoute:
    light: object
    stop_s: float  # route arc length of the stop line


def route_lights(world, route_wps) -> list[LightOnRoute]:
    # ECC-15: ego.get_traffic_light() only works inside a trigger volume, so match every light's stop waypoints
    # (same road and lane, near a route waypoint) to the route up front
    s = chord_s(route_wps)
    xy = np.array([(w.transform.location.x, w.transform.location.y) for w in route_wps])
    found = []
    for light in (a for a in world.get_actors() if a.type_id.startswith("traffic.traffic_light")):
        best = None
        for stop in light.get_stop_waypoints():
            d = np.hypot(*(xy - (stop.transform.location.x, stop.transform.location.y)).T)
            for i in np.flatnonzero(d < _STOP_MATCH):
                same = (route_wps[i].road_id, route_wps[i].lane_id) == (stop.road_id, stop.lane_id)
                if same and (best is None or d[i] < best[0]):
                    best = (d[i], float(s[i]))
        if best is not None:
            found.append(LightOnRoute(light, best[1]))
    return sorted(found, key=lambda lo: lo.stop_s)


# --- sites found on the loaded map ---------------------------------------------------------------------------


_SITE_STEP = 50.0  # m between the waypoints a site search walks
_HIGHWAY_M = 700.0  # m, length of the straight inner-lane run of the `highway` site
# CARLA yaw runs clockwise seen from above: a left turn lowers it by about 90 deg
_LEFT_TURN_DEG = (-110.0, -70.0)
# route s of the cross lane the ego joins: unprotected_left's stream is at s = 80 + 2, its lanes -+1.75 m
_STREAM_S = 81.75


def _turn_deg(a, b) -> float:
    return (b.transform.rotation.yaw - a.transform.rotation.yaw + 180.0) % 360.0 - 180.0


def _xyz(wp) -> list[float]:
    return [wp.transform.location.x, wp.transform.location.y, wp.transform.location.z]


def _inner_lane(wp, driving) -> bool:
    """A driving lane with a same-direction driving lane on each side (Town04's highway crosses junction boxes)."""
    if wp.lane_type != driving:
        return False
    sides = (wp.get_left_lane(), wp.get_right_lane())
    return all(n is not None and n.lane_type == driving and n.lane_id * wp.lane_id > 0 for n in sides)


def highway_sites(wmap):
    """Routes of _HIGHWAY_M along the inner lane of a straight road with a same-direction lane on each side."""
    import carla

    for wp in wmap.generate_waypoints(_SITE_STEP):
        end = wp
        for _ in range(int(_HIGHWAY_M / _SITE_STEP)):
            nxt = end.next(_SITE_STEP)
            # Town04's highway is cut into 100-600 m roads: follow the lane across them; bends up to 30 deg in all
            if not (nxt and _inner_lane(nxt[0], carla.LaneType.Driving) and abs(_turn_deg(wp, nxt[0])) <= 30.0):
                break
            end = nxt[0]
        else:
            if not wp.is_junction and _inner_lane(wp, carla.LaneType.Driving):
                yield {"start": [*_xyz(wp), wp.transform.rotation.yaw], "goal": _xyz(end)}


def left_turn_sites(world, wmap):
    """Left turns out of a straight stem into an unsignalised junction, started so that the exit lane (the cross road lane the
    ego joins) lies at route s = _STREAM_S, where LiteSim's stream crosses."""
    import carla

    seen = set()
    for entry, _ in wmap.get_topology():
        junction = entry.get_junction() if entry.is_junction else None
        if junction is None or junction.id in seen:
            continue
        seen.add(junction.id)
        pairs = junction.get_waypoints(carla.LaneType.Driving)
        if world.get_traffic_lights_in_junction(junction.id):  # road_id counts connecting roads, not arms
            continue
        for a, b in pairs:
            if not _LEFT_TURN_DEG[0] < _turn_deg(a, b) < _LEFT_TURN_DEG[1]:
                continue
            yaw = math.radians(a.transform.rotation.yaw)
            ax, ay, _ = _xyz(a)
            back_m = _STREAM_S - ((_xyz(b)[0] - ax) * math.cos(yaw) + (_xyz(b)[1] - ay) * math.sin(yaw))
            back, out = (a.previous(back_m) if back_m >= 30.0 else None), b.next(30.0)
            if back and out and not back[0].is_junction and abs(_turn_deg(back[0], a)) < 3.0:  # straight stem
                yield {"start": [*_xyz(back[0]), back[0].transform.rotation.yaw], "goal": _xyz(out[0])}


def resolve_site(world, wmap, site: str) -> dict:
    """{start, goal} of the first match of a route entry's `site` on the loaded map: its coordinates are not known
    without a server (scripts/find_maneuver_sites.py lists every match)."""
    if site not in ("highway", "left_turn"):
        raise ValueError(f"unknown site {site!r}: highway or left_turn")
    for route in highway_sites(wmap) if site == "highway" else left_turn_sites(world, wmap):
        return route
    raise LookupError(f"no {site} site on {wmap.name}")


# --- friction -------------------------------------------------------------------------------------------------


class FrictionController:
    """One `static.trigger.friction` box per zone: CARLA sets the wheels' friction while the ego overlaps it.

    Nothing is applied mid-run (apply_physics_control rebuilds the physics state and zeroes the speed in 0.9.16).
    `update` reports the zone from the tyre friction read-back; `verify` checks the box took effect.
    """

    def __init__(
        self, world, vehicle, zones, tire_scale: float | None, xy, s, actors: list, half_width: float = 8.0  # m: road plus shoulder, a car sliding wide stays on the wet surface
    ):
        import carla

        self.vehicle, self.zones = vehicle, tuple(zones)
        self.base = [w.tire_friction for w in vehicle.get_physics_control().wheels]
        if self.zones:  # CARLA shares a TireConfig between vehicles; this re-apply duplicates the ego's (car still at rest)
            vehicle.apply_physics_control(vehicle.get_physics_control())
        xy, s = np.asarray(xy, float), np.asarray(s, float)
        spawn = vehicle.get_transform().location
        bp_lib = world.get_blueprint_library()
        self.values: list[float] = []
        self._inside = []  # per zone: is a point inside its box
        for z in self.zones:
            # ECC-17: zone.mu is not 1:1 with tire_friction; the calibrated tire_scale replaces it when known
            self.values.append(self.base[0] * (z.mu if tire_scale is None else tire_scale))
            p = xy[(s >= z.s_start) & (s <= z.s_end)]
            if len(p) < 2:
                raise ValueError(f"friction zone {z.s_start}..{z.s_end} m covers fewer than 2 route points")
            d = p[-1] - p[0]
            length = float(np.hypot(*d))
            u = d / length
            lat = float(np.max(np.abs((p - p[0]) @ np.array([-u[1], u[0]]))))
            hw, hl = (
                half_width + lat,
                length / 2,
            )  # shortcut: the box is the chord, widened to hold a curved zone
            c = (p[0] + p[-1]) / 2

            def inside(q, margin=0.0, c=c, u=u, hl=hl, hw=hw):
                r = np.asarray(q, float) - c
                return abs(r @ u) <= hl + margin and abs(r @ np.array([-u[1], u[0]])) <= hw + margin

            # CARLA ignores a box the car already overlaps at spawn: the car body reaches ~2.5 m past its centre
            if inside((spawn.x, spawn.y), _CAR_HALF_LENGTH):
                raise ValueError(f"friction zone starting at s={z.s_start} m overlaps the spawn point")
            if any(inside(q) for q in xy[s < z.s_start - 3.0]):
                raise ValueError(f"friction zone starting at s={z.s_start} m overlaps the route before it")
            bp = bp_lib.find(_FRICTION_TRIGGER)
            for k, v in (
                ("friction", self.values[-1]),
                ("extent_x", hl * 100.0),
                ("extent_y", hw * 100.0),
                ("extent_z", 300.0),
            ):
                bp.set_attribute(k, str(v))  # centimetres, half-extents, strings
            tf = carla.Transform(
                carla.Location(float(c[0]), float(c[1]), spawn.z),
                carla.Rotation(yaw=math.degrees(math.atan2(u[1], u[0]))),
            )
            actors.append(world.spawn_actor(bp, tf))
            self._inside.append(inside)
        self._due: tuple[int, int] | None = None  # (zone index, updates since the ego centre passed s_start)

    def _readback(self) -> list[float]:
        return [w.tire_friction for w in self.vehicle.get_physics_control().wheels]

    def update(self, route_s: float) -> FrictionZone | None:
        """The zone whose box value the wheels currently report (what the car really has), else None."""
        if not self.zones:
            return None  # no read-back RPC on routes without a zone
        i = next((i for i, z in enumerate(self.zones) if z.s_start <= route_s <= z.s_end), None)
        self._due = None if i is None else (i, self._due[1] + 1 if self._due and self._due[0] == i else 1)
        got = self._readback()
        return next(
            (z for z, v in zip(self.zones, self.values, strict=True) if all(abs(g - v) <= 1e-3 for g in got)),
            None,
        )

    def verify(self) -> None:
        """Five ticks after the ego centre passed s_start the wheels must report the box value."""
        if self._due is None or self._due[1] < _VERIFY_TICKS:
            return
        loc = self.vehicle.get_transform().location
        if not self._inside[self._due[0]]((loc.x, loc.y), -_CAR_HALF_LENGTH):
            return  # the car slid out of the box (off the road): dry ground there is correct
        expected, got = [self.values[self._due[0]]] * len(self.base), self._readback()
        if any(abs(g - e) > 1e-3 for g, e in zip(got, expected, strict=True)):
            raise FrictionNotApplied(expected, got)


# --- scripted actors ------------------------------------------------------------------------------------------


def _static_blueprint(bp_lib):
    """The construction cone, else the first box-shaped `static.prop.*` (found by prefix), with a warning."""
    try:
        return bp_lib.find(_CONE)
    except IndexError:
        props = sorted((b for b in bp_lib.filter("static.prop.*") if b.id != _CONE), key=lambda b: b.id)
        if not props:
            raise
        warnings.warn(f"{_CONE} missing in this CARLA build: using {props[0].id}", stacklevel=3)
        return props[0]


class ActorDirector:
    """Places and drives the scenario's non-ego actors. Poses and gap schedules come from LiteSim's ActorManager,
    so cross traffic has exactly LiteSim's gap distribution (scenarios.md §3)."""

    def __init__(self, world, tm, scenario: Scenario, route: Route, rng, actors: list | None = None):
        self.world, self.tm, self.sc = world, tm, scenario
        self.actors = [] if actors is None else actors  # pass Session.actors so cleanup destroys everything
        self._mgr = ActorManager(scenario, route, rng)
        self._kind = {a.id: a for a in scenario.actors if a.kind not in ("cross_stream", "oncoming_stream")}
        self._spawned: dict[int, object] = {}  # ObjectState id -> carla actor
        self._t = 0.0
        self._lead_speed: dict[int, float] = {}
        self.skipped: list[int] = []  # parked / pedestrian ids that failed to spawn

    def _place(self, o):
        import carla

        x, y, _ = convert.lib_to_loc(o.x, o.y, 0.0)
        wmap = self.world.get_map()
        ground = wmap.get_waypoint(carla.Location(x, y, 0.0)).transform.location.z
        transform = carla.Transform(
            carla.Location(x, y, ground + _GROUND_CLEARANCE), carla.Rotation(yaw=convert.lib_to_yaw(o.yaw))
        )
        return transform

    def _spawn_one(self, o, cls, try_only=False, kind=""):
        import carla

        bp_lib = self.world.get_blueprint_library()
        transform = self._place(o)
        bp = (
            _static_blueprint(bp_lib)
            if kind == "static_obstacle"
            else bp_lib.find(_BLUEPRINT.get(cls, _BLUEPRINT[ObjectClass.CAR]))
        )
        if try_only:
            actor = self.world.try_spawn_actor(bp, transform)
        else:
            # curb / map geometry can collide at the road edge: retry with the actor lifted 0, 0.5 and 1 m
            for lift in (0.0, 0.5, 1.0):
                lifted = carla.Transform(
                    carla.Location(transform.location.x, transform.location.y, transform.location.z + lift),
                    transform.rotation,
                )
                actor = self.world.try_spawn_actor(bp, lifted)
                if actor is not None:
                    break
        if actor is not None:
            self.actors.append(actor)
            self._spawned[o.id] = actor
        return actor

    def spawn(self, ego: EgoState) -> list:
        """Spawn lead, parked and pedestrian actors at their initial poses (cross-stream vehicles come in tick)."""
        for o in self._mgr.step(0.0, 0.0, ego, 0.0):
            a = self._kind.get(o.id)
            if a is None:
                continue
            actor = self._spawn_one(o, a.cls, kind=a.kind)
            if actor is None:
                loc = self._place(o).location
                if a.kind == "lead":
                    raise RuntimeError(
                        f"lead actor {a.id} did not spawn at ({loc.x:.1f}, {loc.y:.1f}, {loc.z:.1f})"
                    )
                warnings.warn(f"{a.kind} actor {a.id} skipped: spawn collided", stacklevel=2)
                self.skipped.append(a.id)
                continue
            if a.kind == "lead":
                vehicle = actor
                vehicle.set_autopilot(True, self.tm.get_port())
                self.tm.ignore_lights_percentage(vehicle, 100.0)
                self.tm.distance_to_leading_vehicle(vehicle, 2.0)
                self.tm.auto_lane_change(vehicle, False)
                self._set_lead_speed(a.id, vehicle, a.params["v_cruise"])
        return [self._spawned[i] for i in self._kind if i in self._spawned]

    def _set_lead_speed(self, actor_id, vehicle, speed):
        if self._lead_speed.get(actor_id) != speed:
            self._lead_speed[actor_id] = speed
            self.tm.set_desired_speed(
                vehicle, speed * 3.6
            )  # ECC-39: TM takes km/h; LiteSim's lead brake profile is not enforced

    def tick(self, t: float, ego_route_s: float, ego: EgoState) -> None:
        import carla

        objs = self._mgr.step(self._t, t - self._t, ego, ego_route_s)
        self._t = t
        live_cross = set()
        for o in objs:
            a = self._kind.get(o.id)
            actor = self._spawned.get(o.id)
            vx, vy, _ = convert.vel_to_lib(o.vx, o.vy, 0.0)  # the y flip is its own inverse: library -> CARLA
            if a is None:  # cross-stream vehicle
                live_cross.add(o.id)
                if actor is None:
                    # ECC-38: shortcut: cross vehicles are placed on the straight line the LiteSim layout implies; a curved
                    # cross road needs the lane's own waypoints (find_map_features, G2)
                    actor = self._spawn_one(o, o.cls, try_only=True)
                if actor is not None:
                    # drive it by velocity every tick, without autopilot, so it never yields
                    actor.set_target_velocity(carla.Vector3D(vx, vy, 0.0))
            elif a.kind == "pedestrian_crossing":
                walker = actor
                speed = math.hypot(vx, vy)
                direction = carla.Vector3D(vx / speed, vy / speed, 0.0) if speed > 0 else carla.Vector3D()
                walker.apply_control(carla.WalkerControl(direction, speed))
            elif a.kind in ("cut_in", "idm_vehicle"):
                actor.set_target_velocity(
                    carla.Vector3D(vx, vy, 0.0)
                )  # velocity incl. the lateral blend, every tick
            elif a.kind == "lead":
                p = a.params
                # LiteSim timing: the hold starts when brake_to is reached, then the lead recovers to cruise
                t_hold = p["brake_t"] + (p["v_cruise"] - p["brake_to"]) / p["brake_decel"]
                braking = 0 <= p["brake_t"] <= t < t_hold + p.get("brake_hold", math.inf)
                self._set_lead_speed(a.id, actor, p["brake_to"] if braking else p["v_cruise"])
                if (
                    braking or a.script
                ):  # ECC-39: the TM does not hold a 6-8 m/s^2 profile, so drive the velocity
                    actor.set_target_velocity(carla.Vector3D(vx, vy, 0.0))
        for oid in [i for i in self._spawned if i >= _CROSS_ID and i not in live_cross]:
            gone = self._spawned.pop(oid)  # passed the junction
            self.actors.remove(gone)
            gone.destroy()
