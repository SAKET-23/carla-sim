"""Sensor rig spawn and frame-matched sensor queues (simulation-backends.md §2). `carla` is imported lazily."""

import threading
import time
from collections import defaultdict
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from hybrid_av.sim.carla_backend import convert


@dataclass(frozen=True)
class SensorSpec:
    id: str
    blueprint: str
    attributes: dict[str, str]
    x: float  # mount, library frame relative to base_link (m, rad)
    y: float
    z: float
    yaw: float
    pitch: float = 0.0


def load_rig(path, groups: Collection[str] | None = None) -> list[SensorSpec]:
    """groups None: the sensors with `enabled` true (default true); groups given: those in the groups, `enabled` ignored."""
    return [
        SensorSpec(
            s["id"],
            s["blueprint"],
            {k: str(v) for k, v in s["attributes"].items()},
            s["mount"]["x"],
            s["mount"]["y"],
            s["mount"]["z"],
            s["mount"]["yaw"],
            s["mount"].get("pitch", 0.0),
        )
        for s in yaml.safe_load(Path(path).read_text())["sensors"]
        if (s.get("enabled", True) if groups is None else s.get("group", "base") in groups)
    ]


def rig_world_dt(path) -> float | None:
    """Physics step the rig asks for (`world: {dt: ...}`), None when it does not say."""
    dt = (yaml.safe_load(Path(path).read_text()).get("world") or {}).get("dt")
    return None if dt is None else float(dt)


@dataclass
class SensorQueues:
    """One queue per sensor, matched on `frame`: a missing sensor yields None and a counter, never an old frame."""

    ids: Sequence[str]
    multi: Sequence[str] = ("imu",)  # ECC-07: 1 or 5 IMU samples per tick, all returned as a list
    missing: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    period: dict[str, int] = field(
        default_factory=dict
    )  # frames between deliveries (sensor_tick / dt); absent = 1

    def __post_init__(self):
        self._last: dict[str, int] = {}
        self._q: dict[str, list] = {i: [] for i in self.ids}
        self._cv = threading.Condition()

    def callback(self, sensor_id: str) -> Callable[[Any], None]:
        def put(data):
            with self._cv:
                self._q[sensor_id].append(data)
                self._cv.notify_all()

        return put

    def collect(self, frame: int, timeout: float = 2.0, window: int = 1) -> dict[str, Any]:
        deadline = time.monotonic() + timeout
        with self._cv:
            # a sensor with sensor_tick > dt is not due on every frame; waiting for it would burn the whole timeout.
            # A sensor of period p must fire within its first p frames, so seed it as last seen at frame - 1.
            for i, p in self.period.items():
                if p > 1:
                    self._last.setdefault(i, frame - 1)
            due = {
                i for i in self._q if self.period.get(i, 1) <= 1 or frame - self._last[i] >= self.period[i]
            }
            # ECC-11: camera data can arrive after world.tick() returns, so wait up to `timeout` for every due sensor.
            # window > 1 (capture mode: one collect per n world ticks): a non-multi sensor is satisfied by any datum in
            # (frame - window, frame]; a multi sensor needs the datum of `frame` itself, its last wedge or sample
            self._cv.wait_for(
                lambda: all(
                    any(d.frame >= (frame if i in self.multi else frame - window + 1) for d in self._q[i])
                    for i in due
                ),
                max(deadline - time.monotonic(), 0.0),
            )
            out: dict[str, Any] = {}
            for i, q in self._q.items():
                take = [d for d in q if d.frame <= frame]
                self._q[i] = [d for d in q if d.frame > frame]  # older data is discarded, future data kept
                hit = [d for d in take if d.frame > frame - window]
                if i in self.multi:
                    out[i] = take or None
                else:
                    out[i] = hit[-1] if hit else None
                if hit:
                    self._last[i] = hit[-1].frame
                elif i in due:
                    self.missing[i] += 1
            return out

    def take_matched(self) -> tuple[int, dict[str, Any]] | None:
        """Non-blocking: the oldest frame that every sensor has delivered (data of all frames <= it is consumed), else None.
        Data older than the newest frame all sensors have reached can never match and is dropped."""
        with self._cv:
            common = set.intersection(*({d.frame for d in q} for q in self._q.values()))
            if common:
                f = min(common)
                out = {i: next(d for d in q if d.frame == f) for i, q in self._q.items()}
                for i, q in self._q.items():
                    self._q[i] = [d for d in q if d.frame > f]
                return f, out
            if all(self._q.values()):
                m = min(max(d.frame for d in q) for q in self._q.values())
                for i, q in self._q.items():
                    self._q[i] = [d for d in q if d.frame >= m]
            return None


def spawn_rig(session, ego, specs: Sequence[SensorSpec], queues: SensorQueues) -> list:
    import carla

    bp_lib = session.world.get_blueprint_library()
    sensors = []
    for spec in specs:
        bp = bp_lib.find(spec.blueprint)
        for key, value in spec.attributes.items():
            bp.set_attribute(key, value)
        loc, yaw = convert.mount_to_carla(spec.x, spec.y, spec.z, spec.yaw)
        # ECC-12: mounts are relative to the actor origin (what attach_to uses); pitch flips sign like yaw
        pitch = convert.lib_to_yaw(spec.pitch)
        transform = carla.Transform(carla.Location(*loc), carla.Rotation(pitch=pitch, yaw=yaw))
        sensor = session.world.spawn_actor(bp, transform, attach_to=ego)
        session.actors.append(sensor)  # tracked first so cleanup finds it even if listen() fails
        sensor.listen(queues.callback(spec.id))
        sensors.append(sensor)
    return sensors
