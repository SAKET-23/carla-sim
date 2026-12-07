"""CARLA sensor data -> evidence-pack streams (viz/evidence/pack.py formats). No `carla` import: works on the datum objects."""

import math
from collections.abc import Collection, Sequence
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from hybrid_av.eval.recorder import _ATTRS, VIEWS, to_rgb
from hybrid_av.sim.carla_backend import convert
from hybrid_av.sim.carla_backend.sensors import SensorSpec

RGB, SEM, LIDAR, RADAR = (
    "sensor.camera.rgb",
    "sensor.camera.semantic_segmentation",
    "sensor.lidar.ray_cast",
    "sensor.other.radar",
)


def write_evidence_rig(rig: Path, groups: Collection[str], views: Sequence[str], out: Path) -> Path:
    """A rig YAML with the sensors of `groups` (their `enabled` flag ignored, like load_rig with groups) plus the recording views."""
    sensors = [
        {k: v for k, v in s.items() if k not in ("enabled", "group")}
        for s in yaml.safe_load(rig.read_text())["sensors"]
        if s.get("group", "base") in groups
    ]
    for v in views:
        m = VIEWS[v]
        sensors.append(
            {
                "id": v,
                "blueprint": RGB,
                "attributes": _ATTRS,
                "mount": {"x": m["x"], "y": 0.0, "z": m["z"], "yaw": 0.0, "pitch": float(m["pitch"])},
            }
        )
    out.write_text(yaml.safe_dump({"sensors": sensors}))
    return out


def lidar_base(datum, spec: SensorSpec) -> np.ndarray:
    """(N,4) x y z intensity in base_link (sensor frame -> y flip -> mount)."""
    pts = convert.lidar_to_lib(np.frombuffer(datum.raw_data, np.float32))
    c, s = math.cos(spec.yaw), math.sin(spec.yaw)
    out = pts.copy()
    out[:, 0] = c * pts[:, 0] - s * pts[:, 1] + spec.x
    out[:, 1] = s * pts[:, 0] + c * pts[:, 1] + spec.y
    out[:, 2] = pts[:, 2] + spec.z
    return out


def radar_base(datum, spec: SensorSpec, idx: int) -> np.ndarray:
    """(M,5) range, azimuth in base_link, altitude, velocity (CARLA semantics: negative toward the sensor), sensor index."""
    d = convert.radar_to_lib(np.frombuffer(datum.raw_data, np.float32), spec.id)
    return np.array([[r.depth, r.azimuth + spec.yaw, r.altitude, r.velocity, idx] for r in d]).reshape(-1, 5)


def semantic_ids(datum) -> np.ndarray:
    """(H,W) uint8 CARLA semantic class ids (the R channel of the BGRA buffer)."""
    return np.frombuffer(datum.raw_data, np.uint8).reshape(datum.height, datum.width, 4)[:, :, 2].copy()


def extract(data: dict, specs: Sequence[SensorSpec], full: bool) -> tuple[dict, dict]:
    """(arrays, raw_images) from one tick of CarlaSim.last_sensor_data. A sensor whose frame was late is just absent.
    Radar every tick; LiDAR and cameras only when `full`."""
    by_id = {s.id: s for s in specs}
    arrays: dict[str, np.ndarray] = {}
    images: dict[str, Image.Image | np.ndarray] = {}
    radars = []
    for sid, datum in data.items():
        spec = by_id.get(sid)
        if datum is None or spec is None:
            continue
        if spec.blueprint == RADAR:
            radars.append(radar_base(datum, spec, len(radars)))
        elif full and spec.blueprint == LIDAR:
            arrays.setdefault("lidar", lidar_base(datum, spec))
        elif full and spec.blueprint == RGB:
            images[sid] = to_rgb(datum)
        elif full and spec.blueprint == SEM:
            images[sid] = semantic_ids(datum)
    if radars:
        arrays["radar"] = np.concatenate(radars)
    return arrays, images


def estimate_bytes_per_tick(specs: Sequence[SensorSpec], record_every: int, dt: float) -> float:
    """Disk per stack tick: JPEG q85 ~0.3 B/px, class-id PNG ~0.05 B/px, LiDAR float16 x4 ~0.7 compression, radar float64."""
    full = 0.0
    for s in specs:
        a = s.attributes
        if s.blueprint == RGB:
            full += 0.3 * int(a["image_size_x"]) * int(a["image_size_y"])
        elif s.blueprint == SEM:
            full += 0.05 * int(a["image_size_x"]) * int(a["image_size_y"])
        elif s.blueprint == LIDAR:
            full += 0.7 * 8 * float(a["points_per_second"]) / float(a.get("rotation_frequency", 20))
    radar = sum(40 * float(s.attributes["points_per_second"]) * dt for s in specs if s.blueprint == RADAR)
    return full / record_every + radar + 2000
