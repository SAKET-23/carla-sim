"""A driving ego with Traffic Manager traffic and walkers, for dataset generation. `carla` is imported lazily."""

import random
import re
from dataclasses import dataclass, replace
from pathlib import Path

import yaml

from hybrid_av.sim.carla_backend.sensors import SensorQueues, SensorSpec, load_rig, spawn_rig

WEATHER = ("ClearNoon", "CloudyNoon", "WetNoon", "HardRainNoon", "ClearSunset", "ClearNight")
_WEATHER_YAML = Path(__file__).resolve().parents[4] / "configs" / "scenarios" / "weather.yaml"
_SENSOR_TIMEOUT = 5.0  # s, wall clock per frame (ECC-11)


@dataclass
class Collector:
    session: object
    ego: object
    queues: SensorQueues
    specs: list[SensorSpec]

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
    session, rng: random.Random, n_vehicles: int, n_walkers: int, spawns: list | None = None
):
    """Spawn up to `n_vehicles` Traffic Manager vehicles (on `spawns`, default the shuffled map spawn points) and
    `n_walkers` walkers with AI controllers; returns the vehicles and walkers (not the controllers).
    Everything is tracked in `session.actors`. A spawn that collides is skipped, so the count can fall short."""
    import carla

    world, tm = session.world, session.tm
    bp_lib = world.get_blueprint_library()
    if spawns is None:
        spawns = world.get_map().get_spawn_points()
        rng.shuffle(spawns)
    spawned = []
    vehicles = bp_lib.filter("vehicle.*")
    for transform in spawns[:n_vehicles]:
        vehicle = world.try_spawn_actor(rng.choice(vehicles), transform)
        if vehicle is not None:
            session.actors.append(vehicle)
            spawned.append(vehicle)
            vehicle.set_autopilot(True, tm.get_port())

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

    spawn_background(session, rng, n_vehicles, n_walkers, spawns)
    return Collector(session, ego, queues, specs)
