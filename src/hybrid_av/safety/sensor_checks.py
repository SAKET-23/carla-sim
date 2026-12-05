"""Stale and frozen sensor checks (X7 A8, topic §4.4). Pure; counted in ticks, never wall clock."""

import numpy as np


def image_hash(img: np.ndarray) -> bytes:
    """16x16 nearest-sample downsample of the image."""
    rows = np.linspace(0, img.shape[0] - 1, 16).astype(int)
    cols = np.linspace(0, img.shape[1] - 1, 16).astype(int)
    return np.ascontiguousarray(img[rows][:, cols]).tobytes()


def lidar_hash(points: np.ndarray) -> bytes:
    return len(points).to_bytes(4, "little") + np.ascontiguousarray(points[:64], dtype=np.float32).tobytes()


class StaleDetector:
    def __init__(self, period_ticks: dict[str, int], stale_ticks: int = 4) -> None:
        self.period, self.n, self.last = period_ticks, stale_ticks, {}

    def update(self, tick: int, arrived: set[str]) -> frozenset[str]:
        """Sensors silent for stale_ticks expected periods; a sensor never heard from counts from its first call."""
        for s in self.period:
            if s in arrived or s not in self.last:
                self.last[s] = tick
        return frozenset(s for s, p in self.period.items() if tick - self.last[s] >= self.n * p)


class FrozenDetector:
    def __init__(self, speed_gate: float = 1.0, repeats: int = 3) -> None:
        self.gate, self.repeats, self.state = speed_gate, repeats, {}

    def update(self, sensor: str, h: bytes, ego_speed: float) -> bool:
        if ego_speed <= self.gate:  # a stopped ego sees identical frames: restart the run on leaving the gate
            self.state.pop(sensor, None)
            return False
        last, run = self.state.get(sensor, (None, 0))
        run = run + 1 if h == last else 1
        self.state[sensor] = (h, run)
        return run >= self.repeats
