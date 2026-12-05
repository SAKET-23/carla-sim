"""FusionGraph: GTSAM factor graph over LiDAR-odometry keys (pose, velocity, IMU bias), full iSAM2 mode.

Frames: poses and velocities are in the map frame, Z up; the IMU measures body specific force. Keys are the
add_odometry arrivals; the first call carries the absolute initial pose, later calls the relative pose
k-1 -> k. IMU samples are buffered and preintegrated between keys; wheel and GNSS factors attach to the latest
key (feed odometry for time t first; shortcut: a fix is placed on the key before it, error at most one odometry
period). gtsam is imported lazily.

lag_s=None is full iSAM2 (loop factors allowed); lag_s=5.0 is the online IncrementalFixedLagSmoother (gtsam_unstable:
no loop factors, map-pose priors allowed). Odometry and IMU stamps <= the last accepted one are dropped and counted
in `dropped_stamps`. The odometry scale variable gets a fresh timestamp at every key so it is never marginalised.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from hybrid_av.types import EgoState

_G = 9.81
# Initial-pose prior (sigma): position m, roll/pitch rad, yaw rad; velocity m/s; bias (accel m/s^2, gyro rad/s).
_X0_SIGMA = np.array([0.01, 0.01, 0.1, 1.0, 1.0, 1.0])  # gtsam order: rotation (3), translation (3)
_V0_SIGMA = 10.0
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
    # Dead-reckoning limit, m since the last accepted absolute factor. Beyond about 1.8 km without a fix the
    # incremental solver diverges (stale marginal priors in the unobservable yaw/position gauge, see
    # results/slam/known_limits.md); 1000 m keeps a wide margin, and the ODD exits on loc_sigma long before.
    max_dr_m: float = 1000.0
    imu_accel_sigma: float
    imu_gyro_sigma: float
    imu_bias_walk: float


def odom_sigmas(cfg: GraphConfig, dist: float) -> tuple[np.ndarray, np.ndarray]:
    """(rotation sigma (3), translation sigma (3)) of one odometry step of length `dist`."""
    d = max(float(dist), 0.01)
    return np.full(3, cfg.odom_sigma_rot * np.sqrt(d)), np.full(3, cfg.odom_sigma_trans * d)


def _odom_error(rel):
    """Error of a relative-pose measurement whose translation carries the scale variable: (rot (3), trans (3)).

    Analytic Jacobians: the between-pose Jacobians times d(error)/d(between), with
    Jr^-1(r) ~ I + [r]x / 2 + [r]x^2 / 12 for the small rotation residual r (tested against finite differences).
    """
    import gtsam

    t_meas = rel.translation()

    def err(_f, vals, H):
        k = _f.keys()
        x0, x1, sc = vals.atPose3(k[0]), vals.atPose3(k[1]), float(vals.atVector(k[2])[0])
        H1, H2 = np.zeros((6, 6), order="F"), np.zeros((6, 6), order="F")
        B = x0.between(x1, H1, H2)
        r = gtsam.Rot3.Logmap(rel.rotation().between(B.rotation()))
        if H is not None:
            K = np.array([[0, -r[2], r[1]], [r[2], 0, -r[0]], [-r[1], r[0], 0]])
            J = np.zeros((6, 6))
            J[:3, :3] = np.eye(3) + K / 2 + K @ K / 12
            J[3:, 3:] = (1 + sc) * B.rotation().matrix()
            H[0], H[1] = J @ H1, J @ H2
            H[2] = np.r_[np.zeros(3), B.translation()].reshape(6, 1)
        return np.r_[r, (1 + sc) * B.translation() - t_meas]

    return err


def _unwrap(yaw: float, ref: float) -> float:
    return yaw + 2 * np.pi * np.round((ref - yaw) / (2 * np.pi))


class FusionGraph:
    def __init__(self, cfg: GraphConfig, lag_s: float | None):
        import gtsam

        self._gt, self.cfg = gtsam, cfg
        self._S = gtsam.symbol_shorthand.S(0)
        self._X, self._V, self._B = (
            gtsam.symbol_shorthand.X,
            gtsam.symbol_shorthand.V,
            gtsam.symbol_shorthand.B,
        )
        self.lag_s, self.dropped_stamps = lag_s, 0
        self.dr_m = self.dr_s = 0.0  # distance and time since the last accepted absolute factor (GNSS or map)
        self._ts: list[tuple[int, float]] = []  # fixed lag: timestamps of the keys in the pending update
        # QR, not the default Cholesky: with no absolute fix the information matrix spans about 1e17 (stiff IMU
        # and bias chains against a soft absolute yaw/position), so Cholesky threw an indeterminant-system error after about 1 km
        prm = gtsam.ISAM2Params()
        prm.setFactorization("QR")
        if lag_s is None:
            self._smoother, self._full = None, gtsam.ISAM2(prm)
        else:
            from gtsam_unstable import IncrementalFixedLagSmoother

            self._smoother = IncrementalFixedLagSmoother(float(lag_s), prm)
        self._graph, self._values = gtsam.NonlinearFactorGraph(), gtsam.Values()
        self._times: list[float] = []
        self._psi_ref: list[float] = []
        self._last_meas: list[tuple[np.ndarray, np.ndarray]] = []
        self._imu: list[tuple[float, np.ndarray, np.ndarray]] = []
        self._bias = gtsam.imuBias.ConstantBias()  # latest bias estimate, for the r and ax outputs
        p = gtsam.PreintegrationCombinedParams.MakeSharedU(_G)
        p.setAccelerometerCovariance(np.eye(3) * cfg.imu_accel_sigma**2)
        p.setGyroscopeCovariance(np.eye(3) * cfg.imu_gyro_sigma**2)
        p.setBiasAccCovariance(np.eye(3) * cfg.imu_bias_walk**2)
        p.setBiasOmegaCovariance(np.eye(3) * cfg.imu_bias_walk**2)
        p.setIntegrationCovariance(np.eye(3) * 1e-8)
        p.setBiasAccOmegaInit(np.eye(6) * 1e-5)
        self._params = p

    @property
    def _isam(self):
        # getISAM2 returns a snapshot, so it is fetched at every use after an update
        return self._full if self._smoother is None else self._smoother.getISAM2()

    # -- keys ---------------------------------------------------------------------------------------------
    def _flush(self) -> None:
        if not self._graph.size():
            return
        if self._smoother is None:
            self._full.update(self._graph, self._values)
        else:
            from gtsam_unstable import FixedLagSmootherKeyTimestampMap

            ts = FixedLagSmootherKeyTimestampMap()
            for key, t in self._ts:
                ts.insert((key, t))
            self._smoother.update(self._graph, self._values, ts)
            self._ts = []
        self._graph, self._values = self._gt.NonlinearFactorGraph(), self._gt.Values()

    def _live(self, letter: str) -> list[int]:
        """Indices of the live keys of one kind ('x', 'v', 'b'): all of them in full mode."""
        if self._smoother is None:
            return list(range(len(self._times)))
        self._flush()
        sym = self._gt.Symbol
        keys = self._smoother.calculateEstimate().keys()  # gtsam Values is not iterable
        return sorted(sym(k).index() for k in keys if chr(sym(k).chr()) == letter)

    def live_keys(self) -> dict[str, int]:
        return {c: len(self._live(c)) for c in "xvb"}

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
            # constant odometry scale error s (measured translation = (1 + s) * true): P grows linearly with distance
            self._graph.add(
                gtsam.PriorFactorVector(
                    self._S, np.zeros(1), gtsam.noiseModel.Isotropic.Sigma(1, self.cfg.odom_sigma_trans)
                )
            )
            self._values.insert(self._S, np.zeros(1))
            self._values.insert(X(0), pose)
            self._values.insert(V(0), np.zeros(3))
            self._values.insert(B(0), bias)
            self._ts += [(self._S, float(t)), (X(0), float(t)), (V(0), float(t)), (B(0), float(t))]
            self._times.append(float(t))
            self._psi_ref.append(float(pose.rotation().yaw()))
            self._last_meas.append((np.zeros(3), np.zeros(3)))
            self._imu = []
            return
        if t <= self._times[-1]:
            self.dropped_stamps += 1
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
        self.dr_m += dist
        self.dr_s += t - t0
        if cov is None:
            sr, st = odom_sigmas(self.cfg, dist)
            noise = gtsam.noiseModel.Diagonal.Sigmas(np.r_[sr, st])
        else:
            noise = gtsam.noiseModel.Gaussian.Covariance(np.asarray(cov, float))
        self._graph.add(gtsam.CustomFactor(noise, [X(k - 1), X(k), self._S], _odom_error(rel)))
        self._graph.add(gtsam.CombinedImuFactor(X(k - 1), V(k - 1), X(k), V(k), B(k - 1), B(k), pim))
        self._values.insert(X(k), pose1)
        self._values.insert(V(k), (pose1.translation() - pose0.translation()) / (t - t0))
        self._values.insert(B(k), bias0)
        self._ts += [(self._S, float(t)), (X(k), float(t)), (V(k), float(t)), (B(k), float(t))]
        self._times.append(float(t))
        self._psi_ref.append(_unwrap(float(pose1.rotation().yaw()), self._psi_ref[-1]))
        self._last_meas.append((used[-1][1], used[-1][2]))

    def add_imu(self, t: float, accel: np.ndarray, gyro: np.ndarray) -> None:
        if self._times and t <= max(self._times[-1], self._imu[-1][0] if self._imu else -np.inf):
            self.dropped_stamps += 1
            return
        self._imu.append((float(t), np.asarray(accel, float), np.asarray(gyro, float)))

    def _stale(self, t: float) -> bool:
        """A measurement older than the latest key cannot attach to it: drop and count (equal is the normal case)."""
        if t < self._times[-1]:
            self.dropped_stamps += 1
            return True
        return False

    def add_wheel(self, t: float, v: float) -> None:
        gtsam, k = self._gt, self._need_key()
        if self._stale(t):
            return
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

        The fix is gated on the innovation covariance S = P + R, P the pose marginal (it grows linearly with
        distance through the odometry scale variable): inside `gnss_reentry_chi2` it is added Gaussian (a fix
        returning after a long dropout), outside it Huber (an isolated or biased fix).
        """
        gtsam, cfg, k = self._gt, self.cfg, self._need_key()
        if self._stale(t):
            return
        xyz = np.asarray(xyz, float)
        R = np.eye(3) * cfg.gnss_sigma**2 if cov is None else np.asarray(cov, float)
        self._flush()
        pose = self._isam.calculateEstimatePose3(self._X(k))
        Rb = pose.rotation().matrix()
        P = Rb @ self._isam.marginalCovariance(self._X(k))[3:, 3:] @ Rb.T
        r = xyz - pose.translation()
        inside = float(r @ np.linalg.solve(P + R, r)) <= cfg.gnss_reentry_chi2
        if inside:  # a downweighted outlier does not count as an absolute fix
            self.dr_m = self.dr_s = 0.0
        base = gtsam.noiseModel.Gaussian.Covariance(R)
        noise = (
            base
            if inside
            else gtsam.noiseModel.Robust.Create(
                gtsam.noiseModel.mEstimator.Huber.Create(cfg.gnss_huber_k), base
            )
        )
        self._graph.add(gtsam.GPSFactor(self._X(k), xyz, noise))

    def add_map_pose(self, t: float, T: np.ndarray, cov: np.ndarray) -> None:
        """A map-frame prior on the latest key (needs no old state, so it is valid under the fixed lag).

        `cov` is 6x6 ordered [rot, trans] with map-frame perturbations, as `MatchResult.cov`; it is rotated into
        gtsam's body-frame tangent. A rejected match must not call this: no factor is added for it.
        """
        gtsam, k = self._gt, self._need_key()
        if self._stale(t):
            return
        T = np.asarray(T, float)
        Rr = np.kron(np.eye(2), T[:3, :3].T)
        noise = gtsam.noiseModel.Gaussian.Covariance(Rr @ np.asarray(cov, float) @ Rr.T)
        self._graph.add(gtsam.PriorFactorPose3(self._X(k), gtsam.Pose3(T), noise))
        self.dr_m = self.dr_s = 0.0

    def add_loop(self, t_i: float, t_j: float, T_rel: np.ndarray, cov: np.ndarray) -> None:
        """Between factor from the key nearest `t_i` to the one nearest `t_j` (offline full graph only)."""
        if self.lag_s is not None:
            raise ValueError("the online fixed-lag graph takes no loop factors")
        gtsam, ts = self._gt, np.asarray(self._times)
        i, j = (int(np.argmin(np.abs(ts - t))) for t in (t_i, t_j))
        noise = gtsam.noiseModel.Gaussian.Covariance(np.asarray(cov, float))
        self._graph.add(
            gtsam.BetweenFactorPose3(self._X(i), self._X(j), gtsam.Pose3(np.asarray(T_rel, float)), noise)
        )

    @property
    def status(self) -> str:
        """DEAD_RECKONING_LIMIT once `max_dr_m` has been driven since the last accepted GNSS or map factor."""
        return "DEAD_RECKONING_LIMIT" if self.dr_m >= self.cfg.max_dr_m else "OK"

    def sigma_floor(self) -> float:
        """Horizontal 1-sigma (m) that odometry alone has grown to over `dr_m`: scale error plus the lateral
        error of a heading random walk. `estimate` never reports less past the limit, so an over-confident
        solver cannot look good there.
        """
        d = self.dr_m
        return float(np.hypot(self.cfg.odom_sigma_trans * d, self.cfg.odom_sigma_rot * d**1.5))

    def estimate(self, t: float) -> tuple[EgoState, np.ndarray]:
        """State at the key nearest `t` and its 6x6 covariance, ordered [x, y, z, rot x, rot y, rot z], map frame.

        Past the dead-reckoning limit (`status`) the horizontal covariance is floored at `sigma_floor()`.
        """
        self._flush()
        live = np.asarray(self._live("x"))
        k = int(live[np.argmin(np.abs(np.asarray(self._times)[live] - t))])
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
        short = self.sigma_floor() ** 2 - float(np.linalg.eigvalsh(P[:2, :2])[-1])
        if (
            self.status != "OK" and short > 0
        ):  # before the limit the graph's own (IMU-aided) covariance stands
            P[:2, :2] += short * np.eye(2)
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
