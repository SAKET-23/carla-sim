"""Frame recorder for showcase videos: wraps a CarlaSim, saves each view's camera image as JPEG per tick."""

import csv
from pathlib import Path

import numpy as np
from PIL import Image

# lib-frame mounts (CarlaSim sensor spawn flips pitch: lib +pitch = camera looking down)
VIEWS = {
    "chase": {"x": -6.5, "z": 2.8, "pitch": np.radians(12.0)},
    "front": {"x": 1.5, "z": 1.6, "pitch": 0.0},  # camera_front of configs/sensors/carla_rig.yaml
    "bev": {"x": 0.0, "z": 40.0, "pitch": np.radians(90.0)},
}
_ATTRS = {"image_size_x": "1280", "image_size_y": "720", "fov": "90", "sensor_tick": "0.0"}


def write_rig(path: Path, views) -> Path:
    """A sensor-rig YAML (the format load_rig reads) holding only the recording cameras."""
    import yaml

    sensors = [
        {
            "id": v,
            "blueprint": "sensor.camera.rgb",
            "attributes": _ATTRS,
            "mount": {
                "x": VIEWS[v]["x"],
                "y": 0.0,
                "z": VIEWS[v]["z"],
                "yaw": 0.0,
                "pitch": float(VIEWS[v]["pitch"]),
            },
        }
        for v in views
    ]
    path.write_text(yaml.safe_dump({"sensors": sensors}))
    return path


def to_rgb(image) -> Image.Image:
    a = np.frombuffer(image.raw_data, np.uint8).reshape(image.height, image.width, 4)
    return Image.fromarray(a[:, :, 2::-1])  # BGRA -> RGB


class Recorder:
    """Sim wrapper: after reset and every step, saves frames of every `every`-th observation.

    Observation k (k = 0 at reset, k steps done after) is the state in trace row k, so tick == trace row index.
    The last observation has no trace row; make_video ignores it.
    """

    def __init__(self, sim, out: Path, views, every: int = 2, quality: int = 90):
        self._sim, self.out, self.views, self.every, self.quality = (
            sim,
            Path(out),
            list(views),
            every,
            quality,
        )
        for v in self.views:
            (self.out / v).mkdir(parents=True, exist_ok=True)
        self._csv = (self.out / "frames.csv").open("w", newline="")
        self._w = csv.writer(self._csv)
        self._w.writerow(["view", "file", "tick", "sim_time", "carla_frame"])
        self.k = 0

    def __getattr__(self, name):
        return getattr(self._sim, name)

    def _save(self, sim_time: float) -> None:
        if self.k % self.every:
            return
        for v in self.views:
            img = self._sim.last_sensor_data.get(v)
            if (
                img is None
            ):  # late camera frame (counted in SensorQueues.missing): leave a gap, never a stale frame
                continue
            rel = f"{v}/{self.k:06d}.jpg"
            to_rgb(img).save(self.out / rel, quality=self.quality)
            self._w.writerow([v, rel, self.k, f"{sim_time:.4f}", self._sim.last_frame])

    def reset(self, scenario):
        self.k = 0
        obs = self._sim.reset(scenario)
        self._save(obs.ego.t)
        return obs

    def step(self, cmd):
        obs, info = self._sim.step(cmd)
        self.k += 1
        self._save(info.sim_time)
        return obs, info

    def close(self) -> None:
        try:
            self._csv.close()
        finally:
            self._sim.close()
