"""A driving ego with Traffic Manager traffic and walkers, for dataset generation. `carla` is imported lazily."""

import random
import re
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import yaml

from hybrid_av.sim.carla_backend.sensors import SensorQueues, SensorSpec, load_rig, spawn_rig

WEATHER = ("ClearNoon", "CloudyNoon", "WetNoon", "HardRainNoon", "ClearSunset", "ClearNight")
_WEATHER_YAML = Path(__file__).resolve().parents[4] / "configs" / "scenarios" / "weather.yaml"
_SENSOR_TIMEOUT = 5.0  # s, wall clock per frame (ECC-11)
FAR_WALKER_M = 60.0  # a walker farther than this from the ego is moved into the ring
LIDAR_Z = 1.9  # m, the rig LiDAR height over the ego origin: occlusion rays start here
MAX_RESPAWN = 20  # walkers moved per refresh (spawn cost); the rest wait for the next one
_CYCLES = (
    "crossbike",
    "century",
    "omafiets",
)  # two-wheeler blueprints that CARLA_ACTOR_TO_CLASS calls Cyclist


def plan_walker_respawn(
    ego_xy,
    walker_xy: np.ndarray,
    candidates: np.ndarray,
    radius_m: tuple[float, float],
    rng,
    far_m: float = FAR_WALKER_M,
) -> tuple[list[tuple[int, int]], int]:
    """Moves (walker index, candidate index) for every walker farther than `far_m` from the ego, each onto a distinct
    candidate inside the `radius_m` ring; and the number of far walkers left without one (ring candidates ran out)."""
    ego = np.asarray(ego_xy, float)
    far = np.flatnonzero(np.hypot(*(np.asarray(walker_xy, float).reshape(-1, 2) - ego).T) > far_m)
    d = np.hypot(*(np.asarray(candidates, float).reshape(-1, 2) - ego).T)
    ring = rng.permutation(np.flatnonzero((d >= radius_m[0]) & (d <= radius_m[1])))
    return [(int(w), int(c)) for w, c in zip(far, ring, strict=False)], max(0, len(far) - len(ring))


def _clear(world, eye, at) -> bool:
    """No geometry between `eye` and chest height at `at` (the ray stops 1 m short, so a walker there does not block itself)."""
    import carla

    d = float(np.hypot(at.x - eye.x, at.y - eye.y))
    if d <= 1.0:
        return True
    k = (d - 1.0) / d
    end = carla.Location(eye.x + (at.x - eye.x) * k, eye.y + (at.y - eye.y) * k, at.z + 1.0)
    return not world.cast_ray(eye, end)


def keep_label(n_points: int, vis_frac: float | None, min_points: int = 10, min_vis: float = 0.05) -> bool:
    """A box is labelled with enough LiDAR points inside, or (visibility rule, when measured) enough visible pixels."""
    return n_points >= min_points or (vis_frac is not None and vis_frac >= min_vis)


@dataclass
class Collector:
    session: object
    ego: object
    queues: SensorQueues
    specs: list[SensorSpec]
    walker_pairs: list = field(default_factory=list)  # (walker, its AI controller)
    _nav: tuple | None = None  # (carla locations, (N, 2) xy) navmesh points, cached

    def tick(self):
        """Advance one tick; returns (snapshot, frame-matched sensor data of that snapshot)."""
        self.session.world.tick()
        snap = self.session.world.get_snapshot()
        return snap, self.queues.collect(snap.frame, _SENSOR_TIMEOUT)

    def tick_matched(self):
        """Advance one tick without waiting; returns (snapshot, (frame, data) once every sensor has the same frame, else None).
        For sensors with a `sensor_tick`, whose fire phase is unknown."""
        self.session.world.tick()
        return self.session.world.get_snapshot(), self.queues.take_matched()

    def refresh_walkers(self, rng, radius_m, far_m=FAR_WALKER_M, n_candidates=2000) -> int:
        """Replace every walker farther than `far_m` from the ego by a new one inside the `radius_m` ring (a walker under
        an AI controller is steered by the navigation crowd, so `set_transform` is not relied on). Call on the tick after a
        saved frame so the new walker is in the snapshot before the next one. Returns the shortfall (walkers not moved)."""
        import carla

        world, session = self.session.world, self.session
        if self._nav is None:
            locs = [
                loc
                for loc in (world.get_random_location_from_navigation() for _ in range(n_candidates))
                if loc
            ]
            self._nav = (locs, np.array([[loc.x, loc.y] for loc in locs]).reshape(-1, 2))
        locs, xy = self._nav
        e = self.ego.get_transform().location
        eye = carla.Location(e.x, e.y, e.z + LIDAR_Z)
        at = [w.get_transform().location for w, _ in self.walker_pairs]
        # a walker the LiDAR cannot see (behind a wall or car) yields no label: treat it as far (results/x0/walkers_diagnosis.md)
        pos = np.array([[a.x, a.y] if _clear(world, eye, a) else [np.inf, np.inf] for a in at]).reshape(-1, 2)
        cand = xy
        if (np.hypot(pos[:, 0] - e.x, pos[:, 1] - e.y) > far_m).any():  # casts only when something will move
            cand = xy.copy()
            d = np.hypot(xy[:, 0] - e.x, xy[:, 1] - e.y)
            for i in np.flatnonzero((d >= radius_m[0]) & (d <= radius_m[1])):
                if not _clear(world, eye, locs[i]):
                    cand[i] = np.inf  # hidden from the LiDAR: not a respawn point
        moves, short = plan_walker_respawn((e.x, e.y), pos, cand, radius_m, rng, far_m)
        moves = moves[:MAX_RESPAWN]
        bp_lib = world.get_blueprint_library()
        walkers, controller_bp = bp_lib.filter("walker.pedestrian.*"), bp_lib.find("controller.ai.walker")
        d = np.hypot(xy[:, 0] - e.x, xy[:, 1] - e.y)
        ring = np.flatnonzero((d >= radius_m[0]) & (d <= radius_m[1]))
        staged = []
        for wi, ci in moves:  # spawn first: a failed spawn keeps the old walker, so the pool does not shrink
            old, old_ctrl = self.walker_pairs[wi]
            at = locs[ci]
            new = world.try_spawn_actor(
                walkers[int(rng.integers(len(walkers)))],
                carla.Transform(carla.Location(at.x, at.y, at.z + 1.0)),
            )
            if new is None:
                short += 1
                continue
            session.actors.append(new)
            ctrl = world.spawn_actor(controller_bp, carla.Transform(), attach_to=new)
            session.actors.append(ctrl)
            if old_ctrl.is_alive:
                old_ctrl.stop()
            for a in (old_ctrl, old):
                if a.is_alive:
                    a.destroy()
                session.actors.remove(a)
            staged.append((wi, new, ctrl))
        world.tick()  # controllers must exist in a ticked world before start()
        for wi, new, ctrl in staged:
            ctrl.start()
            ctrl.go_to_location(locs[int(rng.choice(ring))])
            ctrl.set_max_speed(1.4)
            self.walker_pairs[wi] = (new, ctrl)
        return short

    def set_weather(self, index: int) -> None:
        import carla

        # ECC-42: weather presets are class attributes of WeatherParameters (ClearNight needs 0.9.14+)
        self.session.world.set_weather(getattr(carla.WeatherParameters, WEATHER[index % len(WEATHER)]))


def weather_params(weather: str | dict):
    """A preset name of WEATHER, an entry of configs/scenarios/weather.yaml ("fog"), a dict of
    carla.WeatherParameters fields, or S11's "night_fog sun=<deg> fog=<0..100> base=<family>"."""
    import carla

    if isinstance(weather, dict):
        return carla.WeatherParameters(**weather)
    extra = yaml.safe_load(_WEATHER_YAML.read_text())
    if weather in extra:
        return carla.WeatherParameters(**extra[weather])
    if weather.startswith("night_fog"):
        kv = dict(re.findall(r"(\w+)=(\S+)", weather))
        return carla.WeatherParameters(
            sun_altitude_angle=float(kv["sun"]),
            fog_density=float(kv["fog"]),
            fog_distance=extra["fog"]["fog_distance"],
        )
    if weather not in WEATHER:
        raise ValueError(f"weather {weather!r} is not one of {WEATHER}")
    return getattr(carla.WeatherParameters, weather)


def spawn_background(
    session,
    rng: random.Random,
    n_vehicles: int,
    n_walkers: int,
    spawns: list | None = None,
    n_cyclists: int = 0,
    walker_pairs: list | None = None,
    exclude: str | None = None,
):
    """Spawn up to `n_vehicles` Traffic Manager vehicles (on `spawns`, default the shuffled map spawn points) and
    `n_walkers` walkers with AI controllers; returns the vehicles and walkers (not the controllers).
    Everything is tracked in `session.actors`. A spawn that collides is skipped, so the count can fall short.
    `n_cyclists` bicycles (autopilot, on the spawn points after the vehicles) are added; (walker, controller) pairs are
    appended to `walker_pairs`."""
    import carla

    world, tm = session.world, session.tm
    bp_lib = world.get_blueprint_library()
    if spawns is None:
        spawns = world.get_map().get_spawn_points()
        rng.shuffle(spawns)
    spawned = []
    vehicles = [b for b in bp_lib.filter("vehicle.*") if b.id != exclude]  # exclude: the ego's, so no tyre config is shared
    for transform in spawns[:n_vehicles]:
        vehicle = world.try_spawn_actor(rng.choice(vehicles), transform)
        if vehicle is not None:
            session.actors.append(vehicle)
            spawned.append(vehicle)
            vehicle.set_autopilot(True, tm.get_port())

    bikes = [b for b in vehicles if any(k in b.id for k in _CYCLES)]
    for transform in spawns[n_vehicles : n_vehicles + n_cyclists] if bikes else ():
        bike = world.try_spawn_actor(rng.choice(bikes), transform)
        if bike is not None:
            session.actors.append(bike)
            spawned.append(bike)
            bike.set_autopilot(True, tm.get_port())

    walkers = bp_lib.filter("walker.pedestrian.*")
    controller_bp = bp_lib.find("controller.ai.walker")
    walking = []
    for _ in range(n_walkers):
        loc = (
            world.get_random_location_from_navigation()
        )  # ECC-42: WalkerAIController / navmesh; None when the navmesh has no point
        walker = world.try_spawn_actor(rng.choice(walkers), carla.Transform(loc)) if loc is not None else None
        if walker is None:
            continue
        session.actors.append(walker)
        spawned.append(walker)
        controller = world.spawn_actor(controller_bp, carla.Transform(), attach_to=walker)
        session.actors.append(controller)
        walking.append(controller)
        if walker_pairs is not None:
            walker_pairs.append((walker, controller))
    world.tick()  # controllers must exist in a ticked world before start()
    for controller in walking:
        controller.start()
        target = world.get_random_location_from_navigation()
        if target is not None:
            controller.go_to_location(target)
        controller.set_max_speed(1.4)
    return spawned


def open_collector(
    session,
    rig: Path,
    sensor_ids: list[str],
    seed: int,
    n_vehicles: int = 30,
    n_walkers: int = 40,
    sensor_tick: float | None = None,
    n_cyclists: int = 0,
) -> Collector:
    """Spawn an autopilot ego with the chosen sensors of the rig, `n_vehicles` TM vehicles and `n_walkers` walkers.
    Everything is tracked in `session.actors`, so the session's cleanup destroys it."""
    world, tm = session.world, session.tm
    rng = random.Random(seed)
    bp_lib = world.get_blueprint_library()
    spawns = world.get_map().get_spawn_points()
    rng.shuffle(spawns)

    ego = world.spawn_actor(bp_lib.find("vehicle.tesla.model3"), spawns.pop())
    session.actors.append(ego)
    ego.set_autopilot(True, tm.get_port())
    specs = [s for s in load_rig(rig) if s.id in sensor_ids]
    if sensor_tick is not None:  # sensors then render only every `sensor_tick` s of simulation time
        specs = [replace(s, attributes={**s.attributes, "sensor_tick": str(sensor_tick)}) for s in specs]
    queues = SensorQueues([s.id for s in specs], multi=())
    spawn_rig(session, ego, specs, queues)

    pairs: list = []
    spawn_background(session, rng, n_vehicles, n_walkers, spawns, n_cyclists, pairs)
    return Collector(session, ego, queues, specs, pairs)
