"""9-axis attitude for LIO-SAM's IMU orientation: first-order complementary filter (X4 A7). numpy only."""

import numpy as np
from scipy.spatial.transform import Rotation


def complementary_attitude(
    t: np.ndarray, accel: np.ndarray, gyro: np.ndarray, compass: np.ndarray, *, tau_s: float = 1.0
) -> np.ndarray:
    """(N, 4) xyzw quaternions. Roll and pitch from the accelerometer, yaw from `compass` (rad), each blended with the integrated gyro.

    shortcut: gyro rates are used as Euler rates (small roll/pitch, a road vehicle), upgrade to full kinematics for aerial use.
    """
    meas = np.c_[
        np.arctan2(accel[:, 1], accel[:, 2]),
        np.arctan2(-accel[:, 0], np.hypot(accel[:, 1], accel[:, 2])),
        np.unwrap(compass),
    ]
    ang = np.empty_like(meas)
    ang[0] = meas[0]
    for k in range(1, len(t)):
        dt = t[k] - t[k - 1]
        a = tau_s / (tau_s + dt)
        pred = ang[k - 1] + gyro[k] * dt
        ang[k] = pred + (1 - a) * (
            meas[k] - pred
        )  # meas yaw is unwrapped, so no 2*pi jump enters the innovation
    q = Rotation.from_euler("ZYX", ang[:, ::-1]).as_quat()
    flip = np.cumprod(np.r_[1, np.where(np.sum(q[1:] * q[:-1], axis=1) < 0, -1, 1)])
    return q * flip[:, None]
