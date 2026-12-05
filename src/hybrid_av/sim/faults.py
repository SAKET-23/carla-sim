"""Sensor and node fault events (X7 A8 adds apply_faults here)."""

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True, slots=True)
class FaultEvent:
    target: str  # camera | lidar | radar | radar:<i> | imu | gnss | node:<name>
    kind: Literal["dropout", "frozen", "blind", "kill"]
    t_start: float
    duration: float | None
