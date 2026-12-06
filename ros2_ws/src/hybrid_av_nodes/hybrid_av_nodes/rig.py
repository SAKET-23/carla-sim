"""Sensor rig from configs/sensors/carla_rig.yaml: radar extrinsics and static transforms. Pure: no rclpy."""

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

from hybrid_av.sensors.calibration import Pinhole, pose_matrix
from hybrid_av.sim.carla_backend.sensors import load_rig as load_specs
from hybrid_av.tracking.radar import RadarExtrinsic

_OPTICAL = (
    0.0,
    0.0,
    0.0,
    -math.pi / 2,
    0.0,
    -math.pi / 2,
)  # camera_front (x fwd) -> optical (z fwd, x right, y down)


@dataclass(frozen=True)
class CameraSpec:
    id: str
    frame: str
    width: int
    height: int
    fov_deg: float
    tx: float  # P[0,3] = -fx * baseline for the right camera, else 0


@dataclass(frozen=True)
class Rig:
    radars: list[RadarExtrinsic]
    static_transforms: list[tuple[str, str, tuple[float, ...]]]  # (parent, child, x y z roll pitch yaw)
    cameras: list[CameraSpec] = field(default_factory=list)

    def pinhole(self, camera_id: str) -> Pinhole:
        c = next(
            c for c in self.cameras if c.id == camera_id
        )  # shortcut: RGB cameras only, thermal has no spec
        return Pinhole.from_fov(c.width, c.height, c.fov_deg)

    def T_cam_base(self, camera_id: str) -> np.ndarray:
        """4x4 base_link -> optical frame of the camera (optical child when the frame has one)."""
        parent = {c: (p, xyz) for p, c, xyz in self.static_transforms}
        frame = next((c.frame for c in self.cameras if c.id == camera_id), camera_id)
        frame = frame + "_optical" if frame + "_optical" in parent else frame
        T = np.eye(4)  # T_base_frame
        while frame != "base_link":
            frame, xyz = parent[frame]
            T = pose_matrix(*xyz) @ T
        return np.linalg.inv(T)


def load_rig(path: str | Path) -> Rig:
    """Every sensor frame, enabled or not; each camera_* frame gets an _optical child."""
    radars, transforms, cameras, seen = [], [("base_link", "sensor_kit_link", (0.0,) * 6)], [], set()
    sensors = yaml.safe_load(Path(path).read_text())["sensors"]
    left_y = next((s["mount"]["y"] for s in sensors if s["id"] == "camera_front"), 0.0)
    for s in sensors:
        m = s["mount"]
        pose = (m["x"], m["y"], m["z"], m.get("roll", 0.0), m.get("pitch", 0.0), m["yaw"])
        if s["frame"] not in seen:  # the RGB, depth and semantic cameras share one frame
            seen.add(s["frame"])
            transforms.append(("sensor_kit_link", s["frame"], tuple(float(v) for v in pose)))
            if s["frame"].startswith("camera_"):
                transforms.append((s["frame"], s["frame"] + "_optical", _OPTICAL))
        if s["id"].startswith("radar_"):
            radars.append(RadarExtrinsic(s["id"].removeprefix("radar_"), m["x"], m["y"], m["z"], m["yaw"]))
        if s["blueprint"] == "sensor.camera.rgb":
            a = s["attributes"]
            fx = float(a["image_size_x"]) / (2.0 * math.tan(math.radians(float(a["fov"])) / 2.0))
            baseline = left_y - m["y"] if s["id"] == "camera_front_right" else 0.0
            tx = -fx * baseline
            cameras.append(
                CameraSpec(
                    s["id"], s["frame"], int(a["image_size_x"]), int(a["image_size_y"]), float(a["fov"]), tx
                )
            )
    if "camera_front_right" in seen:
        transforms.append(
            ("camera_front_optical", "camera_thermal", (0.0,) * 6)
        )  # thermal camera: identity to the optical frame
    return Rig(radars, transforms, cameras)


def enabled_radars(path: str | Path, groups=None) -> list[RadarExtrinsic]:
    """The radars the bridge spawns: `Rig.radars` also lists the disabled ones."""
    ids = {s.id for s in load_specs(path, groups)}
    return [r for r in load_rig(path).radars if f"radar_{r.sensor_id}" in ids]


def lidar_to_base(points: np.ndarray, mount: tuple[float, ...]) -> np.ndarray:
    """(N,4) x,y,z,intensity from the lidar frame to base_link. shortcut: yaw-only mounts, add roll/pitch if the rig tilts."""
    x, y, z, roll, pitch, yaw = mount
    if roll or pitch:
        raise ValueError("lidar_to_base supports yaw-only mounts")
    c, s = math.cos(yaw), math.sin(yaw)
    out = points.copy()
    out[:, 0] = c * points[:, 0] - s * points[:, 1] + x
    out[:, 1] = s * points[:, 0] + c * points[:, 1] + y
    out[:, 2] = points[:, 2] + z
    return out
