"""Fake CARLA sensor data for a rig yaml: same keys and datum shape as CarlaSim.last_sensor_data. numpy only."""

from types import SimpleNamespace as NS

import numpy as np

from hybrid_av.sim.carla_backend.sensors import load_rig

# CARLA-docs layout of sensor.lidar.ray_cast_semantic points (24 bytes); confirmed against a real message in B2.
SEMANTIC_RAW = np.dtype(
    [("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("cos", "<f4"), ("index", "<u4"), ("tag", "<u4")]
)


class FakeRigData:
    def __init__(self, rig_yaml: str, n_lidar_points: int = 65000, seed: int = 0, groups=None) -> None:
        self.specs = load_rig(rig_yaml, groups)
        self.n_lidar_points, self.rng = n_lidar_points, np.random.default_rng(seed)

    def frame(self, frame: int, t: float) -> dict:
        return {s.id: self._datum(s, frame, t) for s in self.specs}

    def _datum(self, spec, frame: int, t: float):
        a, rng, bp = spec.attributes, self.rng, spec.blueprint
        base = {"frame": frame, "timestamp": t}
        if bp.startswith("sensor.camera"):
            w, h = int(a["image_size_x"]), int(a["image_size_y"])
            raw = rng.integers(0, 256, (h, w, 4), dtype=np.uint8).tobytes()
            return NS(**base, width=w, height=h, raw_data=raw)
        if bp == "sensor.lidar.ray_cast":
            ch, n = int(a["channels"]), self.n_lidar_points
            raw = rng.uniform(-50, 50, (n, 4)).astype(np.float32).tobytes()
            counts = np.full(ch, n // ch) + (np.arange(ch) < n % ch)  # even split, remainder to low channels
            return NS(**base, channels=ch, raw_data=raw, get_point_count=lambda c, k=counts: int(k[c]))
        if bp == "sensor.lidar.ray_cast_semantic":
            rec = np.zeros(self.n_lidar_points, SEMANTIC_RAW)
            for k in "xyz":
                rec[k] = rng.uniform(-50, 50, len(rec))
            rec["index"], rec["tag"] = rng.integers(0, 50, len(rec)), rng.integers(0, 29, len(rec))
            return NS(**base, channels=int(a["channels"]), raw_data=rec.tobytes())
        if bp == "sensor.other.radar":
            raw = np.column_stack(  # velocity, azimuth, altitude, depth
                [
                    rng.uniform(-5, 5, 20),
                    rng.uniform(-0.3, 0.3, 20),
                    rng.uniform(-0.05, 0.05, 20),
                    rng.uniform(5, 60, 20),
                ]
            ).astype(np.float32)
            return NS(**base, raw_data=raw.tobytes())
        if bp == "sensor.other.imu":
            vec = lambda: NS(x=float(rng.normal()), y=float(rng.normal()), z=float(rng.normal()) + 9.81)
            return [NS(**base, accelerometer=vec(), gyroscope=vec()) for _ in range(5)]
        if bp == "sensor.other.gnss":
            return NS(**base, latitude=48.0 + 1e-4 * t, longitude=11.0, altitude=500.0)
        raise ValueError(f"no fake for blueprint {bp}")
