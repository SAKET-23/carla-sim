"""Multi-object tracker: world-frame CV EKF, M-of-N lifecycle, LiDAR boxes plus radar range rate."""

import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from hybrid_av.geometry import base_to_world, wrap_angle
from hybrid_av.perception.base import Box3D, RadarDetection
from hybrid_av.tracking.association import assign, assign_two_stage, mahalanobis_cost
from hybrid_av.tracking.ekf import cv_predict, update_position, update_radar
from hybrid_av.tracking.imm import ImmConfig, ImmState, imm_combine, imm_predict, imm_update
from hybrid_av.tracking.radar import (
    RadarExtrinsic,
    compensated_range_rate,
    detection_to_base,
    radar_h7,
    radar_jacobian7,
)
from hybrid_av.types import EgoState, ObjectClass, ObjectState, TrackDetail

__all__ = ["RadarExtrinsic", "Tracker", "TrackerConfig"]

_INCOMPATIBLE = 1e9


@dataclass(frozen=True, slots=True)
class TrackerConfig:
    q_accel: float = 2.0
    q_accel_pedestrian: float = 1.0
    sigma_lidar_pos: float = 0.3
    sigma_radar_rr: float = 0.25
    init_sigma_pos: float = 0.5
    init_sigma_vel: float = 5.0
    gate_chi2: float = 9.21
    radar_gate_m: float = 2.5
    radar_max_altitude_deg: float = 5.0
    radar_min_height: float = 0.2
    radar_max_height: float = 2.5
    min_score: float = 0.4
    confirm_m: int = 3
    confirm_n: int = 5
    max_misses: int = 5
    max_misses_tentative: int = 2
    alpha_size: float = 0.3
    max_range: float = 70.0
    class_compat: tuple[tuple[str, str], ...] = (("CAR", "TRUCK"),)
    filter: Literal["cv", "imm"] = "cv"
    sigma_yaw: float = 0.15  # box yaw measurement sigma, rad (imm only)
    radar_sigma_range: float = 0.5  # radar position gate, m (imm only)
    radar_sigma_az: float = 0.1  # large on purpose: radar bearing is poor, rad (imm only)
    radar_rr_gate: float = 3.0  # range-rate gate, sigmas (imm only)
    coast_s: float = 1.0  # confirmed track survives this long without a box (imm only)
    coast_s_pedestrian: float = 0.5
    lost_s: float = 2.0  # a deleted confirmed track keeps its ID this long for recovery
    score_low: float = 0.2  # boxes in [score_low, min_score) only extend existing tracks
    nms_birth_m: float = 1.0  # unmatched boxes closer than this start one track


class _Track:
    def __init__(self, tid: int, box: Box3D, xy: np.ndarray, yaw: float, cfg: TrackerConfig):
        self.id, self.cls = tid, box.cls
        self.x = np.array([xy[0], xy[1], 0.0, 0.0])
        self.P = np.diag([cfg.init_sigma_pos**2] * 2 + [cfg.init_sigma_vel**2] * 2)
        self.z, self.yaw = box.z, yaw
        self.size = np.array([box.length, box.width, box.height])
        self.hits: deque[bool] = deque([True], maxlen=cfg.confirm_n)
        self.misses = 0
        self.last_hit_t = 0.0  # imm lifecycle
        self.lost_t = 0.0
        self.confirmed = cfg.confirm_m <= 1
        self.score = box.score
        self.imm: ImmState | None = None  # set for non-pedestrians when filter == "imm"

    @property
    def pos(self) -> np.ndarray:
        return self.x[:2] if self.imm is None else imm_combine(self.imm)[0][:2]

    @property
    def pos_cov(self) -> np.ndarray:
        return self.P[:2, :2] if self.imm is None else imm_combine(self.imm)[1][:2, :2]

    def blend(self, box: Box3D, yaw: float, a: float) -> None:
        self.z += a * (box.z - self.z)
        self.size += a * (np.array([box.length, box.width, box.height]) - self.size)
        d = wrap_angle(yaw - self.yaw)
        if abs(d) > math.pi / 2:  # boxes are symmetric: use the closer of the two headings
            d = wrap_angle(d + math.pi)
        self.yaw = wrap_angle(self.yaw + a * d)


class Tracker:
    def __init__(
        self, cfg: TrackerConfig, radars: Sequence[RadarExtrinsic], imm: ImmConfig | None = None
    ) -> None:
        self.cfg = cfg
        self._imm_cfg = imm or ImmConfig()
        self._radars = {r.sensor_id: r for r in radars}
        self._compat = {frozenset(p) for p in cfg.class_compat}
        self.reset()

    def reset(self) -> None:
        self._tracks: list[_Track] = []
        self._lost: list[_Track] = []
        self._next_id = 1
        self._t: float | None = None

    def predict(self, t: float) -> None:
        dt = 0.0 if self._t is None else t - self._t
        self._t = t
        if dt <= 0:
            return
        for tr in self._tracks + self._lost:
            if tr.imm is not None:
                tr.imm = imm_predict(tr.imm, dt, self._imm_cfg)
                continue
            q = self.cfg.q_accel_pedestrian if tr.cls == ObjectClass.PEDESTRIAN else self.cfg.q_accel
            tr.x, tr.P = cv_predict(tr.x, tr.P, dt, q)

    def _compatible(self, a: ObjectClass, b: ObjectClass) -> bool:
        return a == b or frozenset((a.name, b.name)) in self._compat

    def update_boxes(self, t: float, boxes: Sequence[Box3D], ego: EgoState) -> None:
        cfg = self.cfg
        if cfg.filter == "imm":
            return self._update_boxes_imm(t, boxes, ego)
        boxes = [b for b in boxes if math.hypot(b.x, b.y) <= cfg.max_range]
        xy = base_to_world(np.array([[b.x, b.y] for b in boxes]).reshape(-1, 2), ego)
        yaws = [b.yaw + ego.psi for b in boxes]

        R = np.eye(2) * cfg.sigma_lidar_pos**2
        cost = mahalanobis_cost(
            np.array([tr.pos for tr in self._tracks]).reshape(-1, 2),
            np.array([tr.pos_cov for tr in self._tracks]).reshape(-1, 2, 2),
            xy,
            np.broadcast_to(R, (len(boxes), 2, 2)),
        )
        for i, tr in enumerate(self._tracks):
            for j, b in enumerate(boxes):
                if not self._compatible(tr.cls, b.cls):
                    cost[i, j] = _INCOMPATIBLE
        matches, unmatched_tracks, unmatched_dets = assign(cost, cfg.gate_chi2)

        for i, j in matches:
            tr = self._tracks[i]
            if tr.imm is None:
                tr.x, tr.P, _ = update_position(tr.x, tr.P, xy[j], R)
                tr.blend(boxes[j], yaws[j], cfg.alpha_size)
            else:
                self._update_imm(tr, xy[j], yaws[j])
                tr.blend(boxes[j], yaws[j], cfg.alpha_size)
                tr.yaw = float(imm_combine(tr.imm, self._imm_cfg.v_min)[0][4])
            tr.score = boxes[j].score
            tr.hits.append(True)
            tr.misses = 0
            tr.confirmed = tr.confirmed or sum(tr.hits) >= cfg.confirm_m
        for i in unmatched_tracks:
            tr = self._tracks[i]
            tr.hits.append(False)
            tr.misses += 1
        self._tracks = [
            tr
            for tr in self._tracks
            if tr.misses < (cfg.max_misses if tr.confirmed else cfg.max_misses_tentative)
        ]
        for j in unmatched_dets:
            if boxes[j].score >= cfg.min_score:
                tr = _Track(self._next_id, boxes[j], xy[j], yaws[j], cfg)
                if cfg.filter == "imm" and tr.cls != ObjectClass.PEDESTRIAN:
                    x = np.array([xy[j][0], xy[j][1], boxes[j].z, 0.0, yaws[j], 0.0, 0.0])
                    sig = [cfg.init_sigma_pos] * 2 + [0.5, cfg.init_sigma_vel, 0.3, 0.5, 2.0]
                    tr.imm = ImmState(
                        np.tile(x, (3, 1)), np.tile(np.diag(np.square(sig)), (3, 1, 1)), np.full(3, 1 / 3)
                    )
                self._tracks.append(tr)
                self._next_id += 1

    def _make_imm_track(self, tid: int, box: Box3D, xy: np.ndarray, yaw: float) -> _Track:
        tr = _Track(tid, box, xy, yaw, self.cfg)
        if tr.cls != ObjectClass.PEDESTRIAN:
            x = np.array([xy[0], xy[1], box.z, 0.0, yaw, 0.0, 0.0])
            sig = [self.cfg.init_sigma_pos] * 2 + [0.5, self.cfg.init_sigma_vel, 0.3, 0.5, 2.0]
            tr.imm = ImmState(
                np.tile(x, (3, 1)), np.tile(np.diag(np.square(sig)), (3, 1, 1)), np.full(3, 1 / 3)
            )
        return tr

    def _hit_imm(self, tr: _Track, box: Box3D, xy: np.ndarray, yaw: float, t: float) -> None:
        if tr.imm is None:
            R = np.eye(2) * self.cfg.sigma_lidar_pos**2
            tr.x, tr.P, _ = update_position(tr.x, tr.P, xy, R)
        else:
            self._update_imm(tr, xy, yaw)
        tr.blend(box, yaw, self.cfg.alpha_size)
        if tr.imm is not None:
            tr.yaw = float(imm_combine(tr.imm, self._imm_cfg.v_min)[0][4])
        tr.score = 0.7 * tr.score + 0.3 * box.score
        tr.hits.append(True)
        tr.misses = 0
        tr.last_hit_t = t
        tr.confirmed = tr.confirmed or sum(tr.hits) >= self.cfg.confirm_m

    def _update_boxes_imm(self, t: float, boxes: Sequence[Box3D], ego: EgoState) -> None:
        cfg = self.cfg
        boxes = [b for b in boxes if math.hypot(b.x, b.y) <= cfg.max_range and b.score >= cfg.score_low]
        hi = [b for b in boxes if b.score >= cfg.min_score]
        lo = [b for b in boxes if b.score < cfg.min_score]
        R = np.eye(2) * cfg.sigma_lidar_pos**2

        def project(bs):
            xy = base_to_world(np.array([[b.x, b.y] for b in bs]).reshape(-1, 2), ego)
            return xy, [b.yaw + ego.psi for b in bs]

        def costs(trs, bs, xy):
            c = mahalanobis_cost(
                np.array([tr.pos for tr in trs]).reshape(-1, 2),
                np.array([tr.pos_cov for tr in trs]).reshape(-1, 2, 2),
                xy,
                np.broadcast_to(R, (len(bs), 2, 2)),
            )
            for i, tr in enumerate(trs):
                for j, b in enumerate(bs):
                    if not self._compatible(tr.cls, b.cls):
                        c[i, j] = _INCOMPATIBLE
            return c

        xy_hi, yaw_hi = project(hi)
        xy_lo, yaw_lo = project(lo)
        cost_lo = costs(self._tracks, lo, xy_lo)
        for i, tr in enumerate(self._tracks):
            if not tr.confirmed:  # tentative tracks never match low-score boxes
                cost_lo[i] = _INCOMPATIBLE
        m_hi, m_lo, unmatched = assign_two_stage(
            costs(self._tracks, hi, xy_hi), cost_lo, cfg.gate_chi2, 0.5 * cfg.gate_chi2
        )
        for i, j in m_hi:
            self._hit_imm(self._tracks[i], hi[j], xy_hi[j], yaw_hi[j], t)
        for i, j in m_lo:
            self._hit_imm(self._tracks[i], lo[j], xy_lo[j], yaw_lo[j], t)
        for i in unmatched:
            tr = self._tracks[i]
            tr.hits.append(False)
            tr.misses += 1
            tr.score *= 0.9
        keep = []
        for tr in self._tracks:
            if tr.confirmed:
                coast = cfg.coast_s_pedestrian if tr.cls == ObjectClass.PEDESTRIAN else cfg.coast_s
                if t - tr.last_hit_t > coast:
                    tr.lost_t = t
                    self._lost.append(tr)
                    continue
            elif tr.misses >= cfg.max_misses_tentative:
                continue
            keep.append(tr)
        self._tracks = keep
        self._lost = [tr for tr in self._lost if t - tr.lost_t <= cfg.lost_s]

        born = {j for _, j in m_hi}
        births: list[int] = []
        for j in sorted((j for j in range(len(hi)) if j not in born), key=lambda j: -hi[j].score):
            if all(np.hypot(*(xy_hi[j] - xy_hi[k])) >= cfg.nms_birth_m for k in births):
                births.append(j)
        if births and self._lost:  # a new box inside a lost track's gate takes its ID back
            cost = costs(self._lost, [hi[j] for j in births], xy_hi[births])
        for n, j in enumerate(births):
            tr = None
            if self._lost:
                i = int(np.argmin(cost[:, n]))
                if cost[i, n] <= cfg.gate_chi2:
                    tr = self._lost.pop(i)
                    cost = np.delete(cost, i, axis=0)
                    tr.confirmed, tr.misses = False, 0
                    tr.hits = deque([False] * (cfg.confirm_n - 1), maxlen=cfg.confirm_n)
                    self._hit_imm(tr, hi[j], xy_hi[j], yaw_hi[j], t)
            if tr is None:
                tr = self._make_imm_track(self._next_id, hi[j], xy_hi[j], yaw_hi[j])
                tr.last_hit_t = t
                self._next_id += 1
            self._tracks.append(tr)

    def _update_imm(self, tr: _Track, xy: np.ndarray, yaw: float) -> None:
        if imm_combine(tr.imm, self._imm_cfg.v_min)[0][3] < -1.0:  # reversed: flip to the forward heading
            F = np.diag([1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0])
            x = tr.imm.x * np.array([1, 1, 1, -1, 1, 1, -1])
            x[:, 4] = wrap_angle(x[:, 4] + math.pi)
            tr.imm = ImmState(x, F @ tr.imm.P @ F, tr.imm.mu)
        ref = imm_combine(tr.imm, self._imm_cfg.v_min)[0][4]
        d = wrap_angle(yaw - ref)
        if abs(d) > math.pi / 2:  # box yaw has a 180 degree ambiguity
            d = wrap_angle(d + math.pi)
        H = np.zeros((3, 7))
        H[0, 0] = H[1, 1] = H[2, 4] = 1.0
        R = np.diag([self.cfg.sigma_lidar_pos**2] * 2 + [self.cfg.sigma_yaw**2])
        tr.imm = imm_update(
            tr.imm, np.array([xy[0], xy[1], ref + d]), lambda s: s[[0, 1, 4]], lambda s: H, R, wrap=(2,)
        )

    def _update_radar_imm(self, dets: Sequence[RadarDetection], ego: EgoState, ego_cov) -> None:
        cfg = self.cfg
        max_alt = math.radians(cfg.radar_max_altitude_deg)
        groups: dict[int, list[tuple[float, np.ndarray]]] = {}
        for det in dets:
            ext = self._radars.get(det.sensor_id)
            if ext is None or abs(det.altitude) > max_alt or not self._tracks:
                continue
            p = detection_to_base(det, ext)
            if not cfg.radar_min_height <= p[2] <= cfg.radar_max_height:
                continue
            pw, sw = base_to_world(np.array([p[:2], [ext.x, ext.y]]), ego)
            th = math.atan2(*(pw - sw)[::-1])
            c, s = math.cos(th), math.sin(th)
            rot = np.array([[c, -s], [s, c]])
            Rp = rot @ np.diag([cfg.radar_sigma_range, det.depth * cfg.radar_sigma_az]) ** 2 @ rot.T
            cost = mahalanobis_cost(
                np.array([tr.pos for tr in self._tracks]),
                np.array([tr.pos_cov for tr in self._tracks]),
                pw[None],
                Rp[None],
            )[:, 0]
            k = int(np.argmin(cost))
            if cost[k] > cfg.gate_chi2:  # radar never births: an unmatched return is dropped
                continue
            tr, rr = self._tracks[k], compensated_range_rate(det, ext, ego)
            if tr.imm is None:  # pedestrian: 4-state CV EKF
                try:
                    tr.x, tr.P, _ = update_radar(tr.x, tr.P, rr, sw, cfg.sigma_radar_rr**2)
                except ValueError:
                    pass
                continue
            x, P = imm_combine(tr.imm, self._imm_cfg.v_min)
            try:
                J = radar_jacobian7(x, sw)
            except ValueError:  # track within 0.5 m of the radar
                continue
            S = float((J @ P @ J.T)[0, 0]) + cfg.sigma_radar_rr**2
            if (rr - radar_h7(x, sw)) ** 2 > cfg.radar_rr_gate**2 * S:
                continue
            groups.setdefault(k, []).append((rr, sw))
        for k, g in groups.items():
            tr, sw = self._tracks[k], g[0][1]
            rr = float(np.mean([r for r, _ in g]))  # several returns on one track make one update
            x = imm_combine(tr.imm, self._imm_cfg.v_min)[0]
            J = radar_jacobian7(x, sw)
            R = cfg.sigma_radar_rr**2
            if ego_cov is not None:  # ego pose error moves the track's world position: R += J_pos S J_pos'
                Jp = J[:, :2]
                R += float((Jp @ np.asarray(ego_cov)[:2, :2] @ Jp.T)[0, 0])
            tr.imm = imm_update(
                tr.imm,
                np.array([rr]),
                lambda s, sw=sw: np.array([radar_h7(s, sw)]),
                lambda s, sw=sw: radar_jacobian7(s, sw),
                np.array([[R]]),
            )

    def update_radar(
        self, t: float, dets: Sequence[RadarDetection], ego: EgoState, ego_cov: np.ndarray | None = None
    ) -> None:
        if self.cfg.filter == "imm":
            return self._update_radar_imm(dets, ego, ego_cov)
        cfg = self.cfg
        max_alt = math.radians(cfg.radar_max_altitude_deg)
        for det in dets:
            ext = self._radars.get(det.sensor_id)
            if ext is None or abs(det.altitude) > max_alt or not self._tracks:
                continue
            p = detection_to_base(det, ext)
            if not cfg.radar_min_height <= p[2] <= cfg.radar_max_height:  # base_link origin is on the ground
                continue
            pw, sw = base_to_world(np.array([p[:2], [ext.x, ext.y]]), ego)
            dists = [float(np.hypot(*(tr.pos - pw))) for tr in self._tracks]
            k = int(np.argmin(dists))
            if dists[k] > cfg.radar_gate_m:
                continue
            tr = self._tracks[k]
            try:
                tr.x, tr.P, _ = update_radar(
                    tr.x, tr.P, compensated_range_rate(det, ext, ego), sw, cfg.sigma_radar_rr**2
                )
            except ValueError:  # track within 0.5 m of the radar cannot be associated
                continue

    def _object(self, tr: _Track) -> ObjectState:
        yaw, w, a = tr.yaw, 0.0, 0.0
        if tr.imm is None:
            vx, vy, ax, ay = float(tr.x[2]), float(tr.x[3]), 0.0, 0.0
            if self.cfg.filter == "imm":  # pedestrian: heading from velocity
                yaw = math.atan2(vy, vx)
        else:
            x = imm_combine(tr.imm, self._imm_cfg.v_min)[0]
            w, a = float(x[5]), float(x[6])
            c, s = math.cos(x[4]), math.sin(x[4])
            vx, vy, ax, ay = float(x[3] * c), float(x[3] * s), a * c, a * s
        return ObjectState(
            id=tr.id,
            cls=tr.cls,
            x=float(tr.pos[0]),
            y=float(tr.pos[1]),
            z=tr.z,
            yaw=yaw,
            length=float(tr.size[0]),
            width=float(tr.size[1]),
            height=float(tr.size[2]),
            vx=vx,
            vy=vy,
            ax=ax,
            ay=ay,
            pos_cov=tr.pos_cov.copy(),
            yaw_rate=w,
        )

    def tracks(self, confirmed_only: bool = True) -> list[ObjectState]:
        return [self._object(tr) for tr in self._tracks if tr.confirmed or not confirmed_only]

    def track_details(self, confirmed_only: bool = True) -> list[TrackDetail]:
        out = []
        for tr in self._tracks:
            if not (tr.confirmed or not confirmed_only):
                continue
            obj = self._object(tr)
            if tr.imm is None:  # 4-state CV track embedded in the 7-state [x, y, z, v, psi, 0, 0]
                v = math.hypot(obj.vx, obj.vy)
                u = np.array([obj.vx, obj.vy]) / v if v > 1e-6 else np.array([1.0, 0.0])
                n = np.array([-u[1], u[0]])
                x = np.array([obj.x, obj.y, obj.z, v, math.atan2(obj.vy, obj.vx), 0.0, 0.0])
                P = np.zeros((7, 7))
                P[:2, :2] = tr.P[:2, :2]
                P[3, 3] = u @ tr.P[2:, 2:] @ u
                P[4, 4] = n @ tr.P[2:, 2:] @ n / max(v, self._imm_cfg.v_min) ** 2
                mu = np.array([1.0, 0.0, 0.0])
            else:
                x, P = imm_combine(tr.imm, self._imm_cfg.v_min)
                x = x.copy()
                x[4] = tr.yaw
                mu = tr.imm.mu.copy()
            out.append(TrackDetail(obj, x, P, mu, tr.score, tr.misses > 0))
        return out
