"""Synthetic navigation data for FusionGraph: ground truth, noisy odometry, IMU, wheel speed and GNSS."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from hybrid_av.localization.gnss import dropout_mask
from hybrid_av.localization.graph import GraphConfig, odom_sigmas

DT = 0.05  # 20 Hz tick: LiDAR odometry, IMU and wheel; GNSS on every second tick
G = 9.81


@dataclass(frozen=True)
class NavRun:
    t: np.ndarray  # (N,) s
    arc: np.ndarray  # (N,) ground-truth path length, m
    gt_xyz: np.ndarray  # (N, 3)
    gt_psi: np.ndarray  # (N,) heading, rad, unwrapped
    odom: np.ndarray  # (N, 4, 4): [0] is the initial pose, [k] the noisy relative pose k-1 -> k
    imu_accel: np.ndarray  # (N, 3) body specific force over (t[k-1], t[k]]
    imu_gyro: np.ndarray  # (N, 3)
    wheel_v: np.ndarray  # (N,) forward speed
    gnss_xyz: np.ndarray  # (N, 3) valid where gnss_ok
    gnss_ok: np.ndarray  # (N,) bool


def _T(R: np.ndarray, p: np.ndarray) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p
    return T


def make_run(
    path_xy: np.ndarray,
    speed: np.ndarray,
    *,
    seed: int,
    scale_bias: float = 0.0,
    dropouts: Sequence[tuple[float, float]] = (),
    imu_accel_sigma: float = 0.01,
    imu_gyro_sigma: float = 0.0005,
) -> NavRun:
    """Drive the polyline `path_xy` (M, 2) at `speed` (M,) per vertex, sampled at 20 Hz.

    Noise uses exactly the GraphConfig default sigmas (odometry, wheel, GNSS) so a test checks the graph, not a
    sigma mismatch; a per-run odometry scale error is drawn with sigma `odom_sigma_trans`, and `scale_bias` adds to it (0.01 = the 1 %
    of the plan). `dropouts` are arc-length spans (m) without GNSS. IMU sigmas are continuous-time densities.
    """
    rng = np.random.default_rng(seed)
    cfg = GraphConfig(imu_accel_sigma=imu_accel_sigma, imu_gyro_sigma=imu_gyro_sigma, imu_bias_walk=0.0)
    path_xy = np.asarray(path_xy, float)
    sv = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(path_xy, axis=0), axis=1))]
    s, arc = 0.0, []
    while s < sv[-1]:
        arc.append(s)
        s += max(float(np.interp(s, sv, speed)), 0.1) * DT
    arc = np.array(arc)
    n = len(arc)
    xy = np.stack([np.interp(arc, sv, path_xy[:, i]) for i in (0, 1)], 1)
    d = np.gradient(xy, axis=0, edge_order=2)
    psi = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
    xyz = np.c_[xy, np.zeros(n)]
    vw = np.gradient(xyz, DT, axis=0, edge_order=2)
    aw = np.vstack([np.zeros(3), np.diff(vw, axis=0) / DT])
    psi_mid = np.r_[psi[0], 0.5 * (psi[1:] + psi[:-1])]
    rz = Rotation.from_euler("z", psi_mid)
    acc_b = rz.inv().apply(aw + np.array([0.0, 0.0, G]))
    gyro_b = np.zeros((n, 3))
    gyro_b[1:, 2] = np.diff(psi) / DT
    sq = 1.0 / np.sqrt(DT)
    acc_b = acc_b + rng.normal(0.0, imu_accel_sigma * sq, (n, 3))
    gyro_b = gyro_b + rng.normal(0.0, imu_gyro_sigma * sq, (n, 3))

    gt_T = [_T(Rotation.from_euler("z", psi[k]).as_matrix(), xyz[k]) for k in range(n)]
    odom = np.zeros((n, 4, 4))
    scale = 1.0 + scale_bias + rng.normal(0.0, cfg.odom_sigma_trans)  # the graph's scale prior is this sigma
    odom[0] = gt_T[0]
    for k in range(1, n):
        rel = np.linalg.inv(gt_T[k - 1]) @ gt_T[k]
        sr, st = odom_sigmas(cfg, np.linalg.norm(rel[:3, 3]))
        dR = Rotation.from_rotvec(rng.normal(0.0, sr)).as_matrix()
        odom[k] = _T(rel[:3, :3] @ dR, rel[:3, 3] * scale + rng.normal(0.0, st))
    wheel = np.linalg.norm(vw, axis=1) + rng.normal(0.0, cfg.wheel_sigma, n)
    gnss = xyz + rng.normal(0.0, cfg.gnss_sigma, (n, 3))
    ok = (np.arange(n) % 2 == 0) & dropout_mask(arc, dropouts)
    return NavRun(DT * np.arange(n), arc, xyz, psi, odom, acc_b, gyro_b, wheel, gnss, ok)


def run_graph(graph, run: NavRun, *, wheel: bool = True) -> list:
    """Feed a run to a FusionGraph in sensor order; return the online (causal) EgoState after each tick."""
    out = []
    for k, t in enumerate(run.t):
        t = float(t)
        graph.add_imu(t, run.imu_accel[k], run.imu_gyro[k])
        graph.add_odometry(t, run.odom[k])
        if wheel:
            graph.add_wheel(t, float(run.wheel_v[k]))
        if run.gnss_ok[k]:
            graph.add_gnss(t, run.gnss_xyz[k])
        out.append(graph.estimate(t)[0])
    return out
