"""2D line of sight against occluder boxes (parked cars, static obstacles); buildings are ignored."""

import re
from collections.abc import Sequence

import numpy as np

Box = tuple[float, float, float, float, float]  # cx, cy, length, width, yaw


def visible(sensor_xy: tuple[float, float], target_xy: tuple[float, float], boxes: Sequence[Box]) -> bool:
    """False if the segment sensor -> target crosses any box (slab test in the box frame)."""
    p0, d = np.asarray(sensor_xy, float), np.asarray(target_xy, float) - np.asarray(sensor_xy, float)
    for cx, cy, length, width, yaw in boxes:
        c, s = np.cos(yaw), np.sin(yaw)
        o = np.array([c * (p0[0] - cx) + s * (p0[1] - cy), -s * (p0[0] - cx) + c * (p0[1] - cy)])
        u = np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1]])
        lo, hi = 0.0, 1.0
        for k, half in enumerate((length / 2, width / 2)):
            if abs(u[k]) < 1e-12:
                if abs(o[k]) > half:
                    lo = 2.0
                continue
            a, b = sorted(((-half - o[k]) / u[k], (half - o[k]) / u[k]))
            lo, hi = max(lo, a), min(hi, b)
        if lo <= hi:
            return False
    return True


def _field(trace: dict, i: int, f: str) -> np.ndarray:
    return trace[f"act{i}_{f}"]


def first_visible_t(trace: dict, sensor_offset: float = 0.0) -> dict[int, float | None]:
    """First tick time each non-occluder actor is in line of sight of the ego sensor (None: never)."""
    ids = sorted(int(m.group(1)) for k in trace if (m := re.fullmatch(r"act(\d+)_x", k)))
    occ = [int(i) for i in trace.get("occluder_ids", [])]
    sx = trace["x"] + sensor_offset * np.cos(trace["psi"])
    sy = trace["y"] + sensor_offset * np.sin(trace["psi"])
    out: dict[int, float | None] = {}
    for i in (i for i in ids if i not in occ):
        out[i] = None
        for k, t in enumerate(trace["t"]):
            tx, ty = _field(trace, i, "x")[k], _field(trace, i, "y")[k]
            if np.isnan(tx):
                continue
            boxes = [
                tuple(float(_field(trace, j, f)[k]) for f in ("x", "y", "length", "width", "yaw"))
                for j in occ
                if not np.isnan(_field(trace, j, "x")[k])
            ]
            if visible((sx[k], sy[k]), (tx, ty), boxes):
                out[i] = float(t)
                break
    return out
