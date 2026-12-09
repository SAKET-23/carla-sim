"""2D scenes, a footprint collision check on an occupancy grid, and the path metrics shared by the baselines.

Pose = (x, y, psi) of the vehicle centre; the bicycle curvature limit is applied to that point (shortcut: the
rear-axle / centre offset is ignored, fine for a comparison of planners on the same footprint).
"""

from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import distance_transform_edt

from hybrid_av.vehicle.params import VehicleParams

P = VehicleParams()
R_MIN = P.L / np.tan(P.max_steer)  # minimum turning radius of the kinematic bicycle
KAPPA_MAX = 1.0 / R_MIN
_RES = 0.25


@dataclass
class Plan:
    path: np.ndarray | None  # (N, 3) x, y, psi at <= 0.25 m spacing, or None
    time: float  # s, wall clock of the whole search
    nodes: int  # expanded / tree nodes / field steps
    trace: list = field(default_factory=list)  # (polyline (n, 2), t since start) in the order it was found
    stuck: bool = False
    info: dict = field(default_factory=dict)


def _rect_cells(r, X, Y):
    cx, cy, ln, wd, psi = r
    c, s = np.cos(psi), np.sin(psi)
    u, v = (X - cx) * c + (Y - cy) * s, -(X - cx) * s + (Y - cy) * c
    return (np.abs(u) <= ln / 2) & (np.abs(v) <= wd / 2)


class Scene:
    def __init__(self, name, rects, xlim, ylim, start, goal, route_y=None, goal_tol=1.0):
        self.name, self.rects, self.xlim, self.ylim = name, rects, xlim, ylim
        self.start, self.goal, self.route_y, self.goal_tol = start, goal, route_y, goal_tol
        xs = np.arange(xlim[0] + _RES / 2, xlim[1], _RES)
        ys = np.arange(ylim[0] + _RES / 2, ylim[1], _RES)
        X, Y = np.meshgrid(xs, ys)
        self.occ = np.zeros(X.shape, bool)
        for r in rects:
            self.occ |= _rect_cells(r, X, Y)
        # m to the nearest obstacle cell (1e3 when the scene has none)
        self.dist = (
            distance_transform_edt(~self.occ, sampling=_RES) if self.occ.any() else np.full(X.shape, 1e3)
        )
        self.gy, self.gx = np.gradient(self.dist, _RES)
        ul, uw = (
            np.arange(-P.length / 2, P.length / 2 + 1e-9, _RES),
            np.arange(-P.width / 2, P.width / 2 + 1e-9, _RES),
        )
        self._fp = np.array([(a, b) for a in ul for b in uw])  # footprint sample points, body frame

    def cell(self, x, y):
        i = np.floor((np.asarray(y) - self.ylim[0]) / _RES).astype(int)
        j = np.floor((np.asarray(x) - self.xlim[0]) / _RES).astype(int)
        ok = (i >= 0) & (i < self.occ.shape[0]) & (j >= 0) & (j < self.occ.shape[1])
        return np.clip(i, 0, self.occ.shape[0] - 1), np.clip(j, 0, self.occ.shape[1] - 1), ok

    def clearance(self, poses) -> np.ndarray:
        """Per pose: min distance from the footprint to any obstacle (0 when outside the map or touching)."""
        q = np.atleast_2d(poses)
        c, s = np.cos(q[:, 2])[:, None], np.sin(q[:, 2])[:, None]
        px = q[:, 0:1] + self._fp[:, 0] * c - self._fp[:, 1] * s
        py = q[:, 1:2] + self._fp[:, 0] * s + self._fp[:, 1] * c
        i, j, ok = self.cell(px, py)
        return np.where(ok, self.dist[i, j], 0.0).min(1)

    def free(self, poses, margin=0.0) -> bool:
        return bool((self.clearance(poses) > max(margin, 1e-9)).all())


def resample(path, ds=_RES):
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(path[:, :2], axis=0).T))]
    if d[-1] < 1e-9:
        return path[:1, :2]
    s = np.arange(0, d[-1], ds)
    return np.c_[np.interp(s, d, path[:, 0]), np.interp(s, d, path[:, 1])]


def metrics(scene: Scene, plan: Plan) -> dict:
    """success, length, min clearance, max curvature of the xy polyline, feasibility for the bicycle."""
    if plan.path is None:
        return {"success": False, "length": np.nan, "clearance": np.nan, "kappa": np.nan, "feasible": False}
    xy = resample(plan.path)
    h = np.unwrap(np.arctan2(*np.diff(xy, axis=0).T[::-1]))
    pose = np.c_[xy[:-1], h]
    kap = np.abs(h[4:] - h[:-4]) / 1.0 if len(h) > 4 else np.zeros(1)  # heading change over 1 m
    clr = scene.clearance(pose).min()
    ends = np.hypot(*(plan.path[-1, :2] - np.array(scene.goal[:2]))) <= scene.goal_tol
    return {
        "success": bool(ends and clr > 0),
        "length": float(np.hypot(*np.diff(plan.path[:, :2], axis=0).T).sum()),
        "clearance": float(clr),
        "kappa": float(kap.max()),
        "feasible": bool(kap.max() <= 1.15 * KAPPA_MAX),
    }


def _lane_walls(xl, xr, half=3.5):
    return [((xl + xr) / 2, sgn * (half + 2), xr - xl, 4.0, 0.0) for sgn in (1, -1)]


def scenes() -> dict[str, Scene]:
    ry, _car = -1.75, (4.5, 1.9)
    lane = {"xlim": (0, 64), "ylim": (-8, 8), "start": (5, ry, 0.0), "goal": (58, ry, 0.0), "route_y": ry}
    walls = _lane_walls(0, 64)
    u = [(21, 0, 2, 18, 0.0), (14, 8, 14, 2, 0.0), (14, -8, 14, 2, 0.0)]
    row = [(x, 25, 4.7, 1.9, np.pi / 2) for x in (6, 9, 12, 15, 17, 21.7, 24.7, 27.7, 30.7, 33.7)]
    return {
        s.name: s
        for s in [
            Scene("blocked_lane", walls + [(32, ry, 8, 2.5, 0.0)], **lane),  # parked truck in the ego lane
            Scene(
                "parking",
                row
                + [(20, 28.5, 40, 1, 0.0), (20, 14, 8, 3, 0.0)],  # a tight bay (2.8 m) and a block in the lot
                xlim=(0, 40),
                ylim=(0, 30),
                start=(35, 5, np.pi),
                goal=(19.35, 25.3, np.pi / 2),
            ),
            Scene(
                "slalom",
                walls + [(x, y, 1, 1, 0.0) for x, y in [(16, ry), (28, 1.75), (40, ry), (52, 1.75)]],
                **lane,
            ),
            Scene("u_trap", u, xlim=(-5, 50), ylim=(-20, 20), start=(0, 0, 0.0), goal=(40, 0, 0.0)),
        ]
    }
