"""Time alignment between sensors (vision-1 V1-T9): pose interpolation and static-world motion compensation."""

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def interpolate_pose(t: float, poses: list[tuple[float, np.ndarray]]) -> np.ndarray:
    """(4,4) pose at time t from time-sorted (t, 4x4) poses: linear translation, slerp rotation; clamped at the ends."""
    ts = np.array([p[0] for p in poses])
    t = float(np.clip(t, ts[0], ts[-1]))
    i = int(np.clip(np.searchsorted(ts, t, side="right") - 1, 0, len(poses) - 2))
    (t0, A), (t1, B) = poses[i], poses[i + 1]
    a = (t - t0) / (t1 - t0)
    T = np.eye(4)
    T[:3, :3] = Slerp([0.0, 1.0], Rotation.from_matrix([A[:3, :3], B[:3, :3]]))(a).as_matrix()
    T[:3, 3] = (1 - a) * A[:3, 3] + a * B[:3, 3]
    return T


def compensate_points(pts, t_pts: float, t_ref: float, T_wb_pts, T_wb_ref) -> np.ndarray:
    """(N,3) base_link points captured at t_pts (ego pose T_wb_pts) re-expressed in the ego frame at t_ref.

    Assumes a static world; moving objects keep their v*dt error. The times are carried for the caller's logging, the
    poses (e.g. from interpolate_pose at each time) carry the motion.
    """
    p = np.asarray(pts, float).reshape(-1, 3)
    T = np.linalg.inv(T_wb_ref) @ T_wb_pts
    return p @ T[:3, :3].T + T[:3, 3]
