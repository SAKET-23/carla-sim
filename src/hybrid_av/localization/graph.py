"""FusionGraph: GTSAM factor graph over LiDAR-odometry keys (pose, velocity, IMU bias), full iSAM2 mode.

Frames: poses and velocities are in the map frame, Z up; the IMU measures body specific force. Keys are the
add_odometry arrivals; the first call carries the absolute initial pose, later calls the relative pose
k-1 -> k. IMU samples are buffered and preintegrated between keys; wheel and GNSS factors attach to the latest
key (feed odometry for time t first; shortcut: a fix is placed on the key before it, error at most one odometry
period). gtsam is imported lazily. The fixed-lag mode, map-pose and loop factors come in A11.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from hybrid_av.types import EgoState

_G = 9.81
# Initial-pose prior (sigma): position m, roll/pitch rad, yaw rad; velocity m/s; bias (accel m/s^2, gyro rad/s).
_X0_SIGMA = np.array([0.01, 0.01, 0.1, 1.0, 1.0, 1.0])  # gtsam order: rotation (3), translation (3)
_V0_SIGMA = 10.0
_AGREE_FIXES = 10
_AGREE_CHI2 = 7.81  # chi-square 3 dof, 0.95: a fix this close to the estimate counts as agreeing
_B0_SIGMA = np.array([0.05, 0.05, 0.05, 0.001, 0.001, 0.001])


@dataclass(frozen=True, kw_only=True)
class GraphConfig:
    odom_sigma_trans: float = 0.01  # per metre travelled, fraction (calibrated in SL-E07)
    odom_sigma_rot: float = 0.0035  # rad per sqrt(m); starting values, fixed by A11/A19
    wheel_sigma: float = 0.05  # m/s, vx only
    gnss_sigma: float = 1.0  # m
    gnss_huber_k: float = 1.345
    gnss_reentry_chi2: float = (
        16.27  # chi-square 3 dof, 0.999: a fix inside this gate is added Gaussian, outside it Huber
    )
    imu_accel_sigma: float
    imu_gyro_sigma: float
    imu_bias_walk: float


def odom_sigmas(cfg: GraphConfig, dist: float) -> tuple[np.ndarray, np.ndarray]:
    """(rotation sigma (3), translation sigma (3)) of one odometry step of length `dist`."""
    d = max(float(dist), 0.01)
    return np.full(3, cfg.odom_sigma_rot * np.sqrt(d)), np.full(3, cfg.odom_sigma_trans * d)


def _unwrap(yaw: float, ref: float) -> float:
    return yaw + 2 * np.pi * np.round((ref - yaw) / (2 * np.pi))


class FusionGraph:
    def __init__(self, cfg: GraphConfig, lag_s: float | None):
        if lag_s is not None:
            raise NotImplementedError("fixed-lag mode lands in A11")
        import gtsam

        self._gt, self.cfg = gtsam, cfg
        self._X, self._V, self._B = (
            gtsam.symbol_shorthand.X,
            gtsam.symbol_shorthand.V,
            gtsam.symbol_shorthand.B,
        )
        prm = gtsam.ISAM2Params()
        prm.setFactorization("QR")  # Cholesky throws Indeterminant on long GNSS-free chains
        self._isam = gtsam.ISAM2(prm)
        self._graph, self._values = gtsam.NonlinearFactorGraph(), gtsam.Values()
        self._times: list[float] = []
        self._psi_ref: list[float] = []
        self._last_meas: list[tuple[np.ndarray, np.ndarray]] = []
        self._imu: list[tuple[float, np.ndarray, np.ndarray]] = []
        self._bias = gtsam.imuBias.ConstantBias()  # latest bias estimate, for the r and ax outputs
        self._drift_m = (
            0.0  # path length since GNSS last agreed with the estimate for _AGREE_FIXES fixes in a row
        )
        self._agree_run = 0
        p = gtsam.PreintegrationCombinedParams.MakeSharedU(_G)
        p.setAccelerometerCovariance(np.eye(3) * cfg.imu_accel_sigma**2)
        p.setGyroscopeCovariance(np.eye(3) * cfg.imu_gyro_sigma**2)
        p.setBiasAccCovariance(np.eye(3) * cfg.imu_bias_walk**2)
        p.setBiasOmegaCovariance(np.eye(3) * cfg.imu_bias_walk**2)
        p.setIntegrationCovariance(np.eye(3) * 1e-8)
        p.setBiasAccOmegaInit(np.eye(6) * 1e-5)
        self._params = p

    # -- keys ---------------------------------------------------------------------------------------------
    def _flush(self) -> None:
        if self._graph.size():
            self._isam.update(self._graph, self._values)
            self._graph, self._values = self._gt.NonlinearFactorGraph(), self._gt.Values()

    def _need_key(self) -> int:
        if not self._times:
            raise ValueError("add_odometry (the initial pose) must come first")
        return len(self._times) - 1

    def add_odometry(self, t: float, T_rel: np.ndarray, cov: np.ndarray | None = None) -> None:
        gtsam, X, V, B = self._gt, self._X, self._V, self._B
        if not self._times:
            pose = gtsam.Pose3(np.asarray(T_rel, float))
            self._graph.add(gtsam.PriorFactorPose3(X(0), pose, gtsam.noiseModel.Diagonal.Sigmas(_X0_SIGMA)))
            self._graph.add(
                gtsam.PriorFactorVector(V(0), np.zeros(3), gtsam.noiseModel.Isotropic.Sigma(3, _V0_SIGMA))
            )
            bias = gtsam.imuBias.ConstantBias()
            self._graph.add(
                gtsam.PriorFactorConstantBias(B(0), bias, gtsam.noiseModel.Diagonal.Sigmas(_B0_SIGMA))
            )
            self._values.insert(X(0), pose)
            self._values.insert(V(0), np.zeros(3))
            self._values.insert(B(0), bias)
            self._times.append(float(t))
            self._psi_ref.append(float(pose.rotation().yaw()))
            self._last_meas.append((np.zeros(3), np.zeros(3)))
            self._imu = []
            return
        self._flush()
        k, t0 = len(self._times), self._times[-1]
        used = [s for s in self._imu if s[0] <= t]
        if not used:
            raise ValueError("no IMU sample since the last key: add_imu before add_odometry")
        self._imu = [s for s in self._imu if s[0] > t]
        est = self._isam.calculateEstimate()
        pose0, bias0 = est.atPose3(X(k - 1)), est.atConstantBias(B(k - 1))
        self._bias = bias0
        pim = gtsam.PreintegratedCombinedMeasurements(self._params, bias0)
        cursor = t0
        for ti, a, w in used:
            if ti - cursor > 0:
                pim.integrateMeasurement(a, w, ti - cursor)
                cursor = ti
        if t - cursor > 1e-9:
            pim.integrateMeasurement(used[-1][1], used[-1][2], t - cursor)
        T_rel = np.asarray(T_rel, float)
        rel = gtsam.Pose3(T_rel)
        pose1 = pose0.compose(rel)
        dist = float(np.linalg.norm(T_rel[:3, 3]))
        if cov is None:
            sr, st = odom_sigmas(self.cfg, dist)
            noise = gtsam.noiseModel.Diagonal.Sigmas(np.r_[sr, st])
        else:
            noise = gtsam.noiseModel.Gaussian.Covariance(np.asarray(cov, float))
        self._graph.add(gtsam.BetweenFactorPose3(X(k - 1), X(k), rel, noise))
        self._graph.add(gtsam.CombinedImuFactor(X(k - 1), V(k - 1), X(k), V(k), B(k - 1), B(k), pim))
        self._values.insert(X(k), pose1)
        self._values.insert(V(k), (pose1.translation() - pose0.translation()) / (t - t0))
        self._values.insert(B(k), bias0)
        self._times.append(float(t))
        self._psi_ref.append(_unwrap(float(pose1.rotation().yaw()), self._psi_ref[-1]))
        self._last_meas.append((used[-1][1], used[-1][2]))
        self._drift_m += dist

    def add_imu(self, t: float, accel: np.ndarray, gyro: np.ndarray) -> None:
        self._imu.append((float(t), np.asarray(accel, float), np.asarray(gyro, float)))

    def add_wheel(self, t: float, v: float) -> None:
        gtsam, k = self._gt, self._need_key()
        kx, kv = self._X(k), self._V(k)

        def err(_f, vals, H):
            R = vals.atPose3(kx).rotation().matrix()
            a = R.T @ vals.atVector(kv)
            if H is not None:
                H[0] = np.array(
                    [[0.0, -a[2], a[1], 0.0, 0.0, 0.0]]
                )  # d(R'^T v)_x / d(rotation), body-right perturbation
                H[1] = R[:, :1].T
            return np.array([a[0] - v])

        self._graph.add(
            gtsam.CustomFactor(gtsam.noiseModel.Isotropic.Sigma(1, self.cfg.wheel_sigma), [kx, kv], err)
        )

    def add_gnss(self, t: float, xyz: np.ndarray, cov: np.ndarray | None = None) -> None:
        """A position prior on the latest key. Called only while the sensor is present: no fix, no factor.

        The fix is gated on the innovation covariance S = P + R + Q, where P is the pose marginal and Q =
        (odom_sigma_trans * path length since GNSS last agreed)^2 I: the odometry error that has piled up
        while GNSS was away (a systematic scale error is not in P, which only grows with the square root of
        the distance). Inside `gnss_reentry_chi2` the fix is Gaussian (a returning fix after a long dropout),
        outside it Huber (an isolated jump).
        """
        gtsam, cfg, k = self._gt, self.cfg, self._need_key()
        xyz = np.asarray(xyz, float)
        R = np.eye(3) * cfg.gnss_sigma**2 if cov is None else np.asarray(cov, float)
        self._flush()
        pose = self._isam.calculateEstimatePose3(self._X(k))
        Rb = pose.rotation().matrix()
        P = Rb @ self._isam.marginalCovariance(self._X(k))[3:, 3:] @ Rb.T
        r = xyz - pose.translation()
        agree = float(r @ np.linalg.solve(P + R, r))
        q = (cfg.odom_sigma_trans * self._drift_m) ** 2
        inside = float(r @ np.linalg.solve(P + R + q * np.eye(3), r)) <= cfg.gnss_reentry_chi2
        self._agree_run = self._agree_run + 1 if agree <= _AGREE_CHI2 else 0
        if self._agree_run >= _AGREE_FIXES:  # one lucky fix right after a dropout must not end the re-entry
            self._drift_m = 0.0
        base = gtsam.noiseModel.Gaussian.Covariance(R)
        noise = (
            base
            if inside
            else gtsam.noiseModel.Robust.Create(
                gtsam.noiseModel.mEstimator.Huber.Create(cfg.gnss_huber_k), base
            )
        )
        self._graph.add(gtsam.GPSFactor(self._X(k), xyz, noise))

    def estimate(self, t: float) -> tuple[EgoState, np.ndarray]:
        """State at the key nearest `t` and its 6x6 covariance, ordered [x, y, z, rot x, rot y, rot z], map frame."""
        k = int(np.argmin(np.abs(np.asarray(self._times) - t)))
        self._flush()
        pose, vel = (
            self._isam.calculateEstimatePose3(self._X(k)),
            self._isam.calculateEstimateVector(self._V(k)),
        )
        bias = self._bias
        R = pose.rotation().matrix()
        P = self._isam.marginalCovariance(self._X(k))  # gtsam order: rotation, translation (body frame)
        Rr = np.block([[R, np.zeros((3, 3))], [np.zeros((3, 3)), R]])
        P = Rr @ P @ Rr.T
        P = np.block([[P[3:, 3:], P[3:, :3]], [P[:3, 3:], P[:3, :3]]])
        vb = R.T @ vel
        acc, gyr = self._last_meas[k]
        p = pose.translation()
        psi = _unwrap(float(pose.rotation().yaw()), self._psi_ref[k])
        return (
            EgoState(
                t=self._times[k],
                x=float(p[0]),
                y=float(p[1]),
                psi=psi,
                vx=float(vb[0]),
                vy=float(vb[1]),
                r=float(gyr[2] - bias.gyroscope()[2]),
                ax=float(acc[0] - bias.accelerometer()[0]),
            ),
            P,
        )
