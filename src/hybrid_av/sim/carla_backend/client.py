"""CARLA connection, synchronous mode and guaranteed cleanup (simulation-backends.md §2). `carla` is imported lazily."""

import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

_LOAD_WORLD_TIMEOUT = 180.0  # s


@dataclass(frozen=True, slots=True)
class CarlaSimConfig:
    host: str = "localhost"
    # env overrides let several CARLA servers share one pod (G2 session 2): CARLA_PORT / CARLA_TM_PORT
    port: int = field(default_factory=lambda: int(os.environ.get("CARLA_PORT", "2000")))
    tm_port: int = field(default_factory=lambda: int(os.environ.get("CARLA_TM_PORT", "8000")))
    town: str = "Town03_Opt"
    dt: float = 0.05  # stack step
    world_dt: float | None = None  # physics step (fixed_delta_seconds); None = dt. Capture mode: 0.005
    substep_dt: float = 0.01  # max_substep_delta_time
    max_substeps: int = 10
    quality: Literal["Low", "Epic"] = "Low"  # informational; set at server launch
    ego_blueprint: str = "vehicle.tesla.model3"
    sensors: Path | None = None  # configs/sensors/carla_rig.yaml; None = no sensors (RL mode)
    sensor_groups: frozenset[str] | None = None  # rig groups to spawn (A6); None = every enabled sensor
    seed: int = 0
    timeout: float = 20.0
    no_rendering: bool = False  # world.settings.no_rendering_mode; True for RL with no cameras
    tire_friction_scale: float | None = None  # calibrated k* (calibration.md §3); None = use zone.mu
    n_bg_vehicles: int = 0  # background Traffic Manager vehicles (X0 A13); appear in Observation.objects
    n_bg_walkers: int = 0
    n_fleet: int = 0  # fleet mapper vehicles with a LiDAR (X3 A22); results in CarlaSim.last_fleet
    fleet_spawns: tuple = ()  # library-frame (x, y, yaw) per vehicle; empty = shuffled map spawn points
    weather: str | dict | None = (
        None  # traffic.WEATHER preset or WeatherParameters fields; None = scenario default
    )


@dataclass
class Session:
    client: object
    world: object
    tm: object
    actors: list = field(default_factory=list)  # every actor we spawn, destroyed on exit


def substeps(cfg: CarlaSimConfig) -> int:
    """World ticks per stack step."""
    return round(cfg.dt / (cfg.world_dt or cfg.dt))


def connect(cfg: CarlaSimConfig):
    import carla

    client = carla.Client(cfg.host, cfg.port)
    client.set_timeout(cfg.timeout)
    world = client.get_world()
    # ECC-02: map names look like "Carla/Maps/Town03_Opt"; load_world resets settings, so apply_sync runs after it
    if not world.get_map().name.endswith(cfg.town):
        client.set_timeout(
            max(cfg.timeout, _LOAD_WORLD_TIMEOUT)
        )  # the first load of another town can take minutes
        try:
            world = client.load_world(cfg.town)
        finally:
            client.set_timeout(cfg.timeout)
    if world.get_map().name.endswith("_Opt"):
        # LiteSim has no map-parked cars; unload the _Opt maps' ParkedVehicles layer so the scene matches
        world.unload_map_layer(carla.MapLayer.ParkedVehicles)
    return client, world


def apply_sync(world, tm, cfg: CarlaSimConfig):
    """Switch world and Traffic Manager to synchronous mode; returns the original settings."""
    wdt = cfg.world_dt or cfg.dt
    if wdt > cfg.substep_dt * cfg.max_substeps:
        raise ValueError(f"substep config cannot cover dt: {wdt} > {cfg.substep_dt} * {cfg.max_substeps}")
    original = world.get_settings()
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = wdt
    settings.max_substep_delta_time = cfg.substep_dt
    settings.max_substeps = cfg.max_substeps
    settings.no_rendering_mode = cfg.no_rendering
    try:
        world.apply_settings(settings)
        # ECC-02: TM synchronous mode must follow apply_settings; one tick per world.tick()
        tm.set_synchronous_mode(True)
        tm.set_random_device_seed(cfg.seed)
    except BaseException:
        restore(world, tm, original)  # never leave the server frozen
        raise
    return original


def restore(world, tm, original) -> None:
    try:
        tm.set_synchronous_mode(False)
    finally:
        # forced asynchronous: a crashed earlier client may have left `original` synchronous (IC-03)
        original.synchronous_mode = False
        original.fixed_delta_seconds = None
        world.apply_settings(original)


def destroy_actors(client, actors) -> None:
    import carla

    # ECC-03: sensors (and walker AI controllers) must be stopped before destroy, or a late callback can segfault
    for sensor in (
        a for a in actors if a.is_alive and isinstance(a, (carla.Sensor, carla.WalkerAIController))
    ):
        sensor.stop()
    client.apply_batch_sync([carla.command.DestroyActor(a.id) for a in actors])


@contextmanager
def carla_session(cfg: CarlaSimConfig) -> Iterator[Session]:
    client, world = connect(cfg)
    tm = client.get_trafficmanager(cfg.tm_port)
    original = apply_sync(world, tm, cfg)
    s = Session(client, world, tm)
    try:
        yield s
    finally:  # also on exceptions and KeyboardInterrupt
        try:
            destroy_actors(client, s.actors)
        finally:
            restore(world, tm, original)
