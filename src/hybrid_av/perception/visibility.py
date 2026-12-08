"""The GT visibility rule shared by the dataset labels and the evidence scoring: a box needs enough LiDAR points inside."""

import math
import types

import numpy as np

from hybrid_av.sim.carla_backend.traffic import keep_label
from hybrid_av.types import ObjectClass

MIN_POINTS = {  # LiDAR points inside the box, per class (KITTI-like: small, far classes need fewer)
    ObjectClass.CAR: 10, ObjectClass.TRUCK: 10, ObjectClass.CYCLIST: 5, ObjectClass.PEDESTRIAN: 5,
}  # fmt: skip
POINTS_FLOOR = 3  # no box with fewer points is ever labelled
_CLASSES = (
    ObjectClass.CAR,
    ObjectClass.TRUCK,
    ObjectClass.CYCLIST,
    ObjectClass.PEDESTRIAN,
)  # evidence CLASSES order


def points_in_box(pts: np.ndarray, b) -> int:
    d = pts[:, :3] - [b.x, b.y, b.z]
    c, s = math.cos(-b.yaw), math.sin(-b.yaw)
    x, y = c * d[:, 0] - s * d[:, 1], s * d[:, 0] + c * d[:, 1]
    return int(np.sum((abs(x) <= b.length / 2) & (abs(y) <= b.width / 2) & (abs(d[:, 2]) <= b.height / 2)))


def actors_visible(pts: np.ndarray, actors: np.ndarray) -> np.ndarray:
    """(K,) bool for evidence `actors` rows (id cls x y z l w h yaw ...): the dataset's points rule, base_link frame."""
    out = []
    for a in actors:
        b = types.SimpleNamespace(x=a[2], y=a[3], z=a[4], length=a[5], width=a[6], height=a[7], yaw=a[8])
        n = points_in_box(pts, b)
        out.append(n >= POINTS_FLOOR and keep_label(n, None, MIN_POINTS[_CLASSES[int(a[1])]]))
    return np.array(out, bool)
