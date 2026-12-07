"""Multi-object tracker: world-frame CV EKF, M-of-N lifecycle, LiDAR boxes plus radar range rate."""

import math
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from hybrid_av.geometry import base_to_world, wrap_angle
from hybrid_av.perception.base import Box3D, RadarDetection
from hybrid_av.perception.votes import VOTE_CLASSES, vote_posterior
from hybrid_av.tracking.association import assign, assign_two_stage, mahalanobis_cost
from hybrid_av.tracking.ekf import cv_predict, update_position, update_radar
from hybrid_av.tracking.imm import (
    ImmConfig,
    ImmState,
    imm_combine,
    imm_combine_batch,
    imm_predict_batch,
    imm_update_batch,
)
from hybrid_av.tracking.radar import (
    RadarExtrinsic,
    compensated_range_rate,
    detection_to_base,
    radar_ego_jacobian,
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
    vote_eps: float = 0.2  # class-vote likelihood floor (votes only)
    vote_floor: float = 0.02  # posterior floor, keeps recovery possible
    vote_birth: float = 0.5  # person vote that births a box in [score_low, min_score)
    vote_gate_min: float = 0.05  # a track whose posterior for a box's class is below this does not match it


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
        self._comb: tuple[ImmState, tuple[np.ndarray, np.ndarray]] | None = None
        self.v_min = 0.5  # heading unobservable below this speed (ImmConfig.v_min, set by the tracker)
        self.imm: ImmState | None = None  # set for non-pedestrians when filter == "imm"
        self.post: np.ndarray | None = None  # class posterior over VOTE_CLASSES, set by the first class vote

    def _combined(self) -> tuple[np.ndarray, np.ndarray]:
        c = self._comb
        if c is None or c[0] is not self.imm:  # ImmState is replaced, never mutated
            c = self._comb = (self.imm, imm_combine(self.imm, self.v_min))
        return c[1]

    @property
    def pos(self) -> np.ndarray:
        return self.x[:2] if self.imm is None else self._combined()[0][:2]

    @property
    def pos_cov(self) -> np.ndarray:
        return self.P[:2, :2] if self.imm is None else self._combined()[1][:2, :2]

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
        trs = self._tracks + self._lost
        imm = [tr for tr in trs if tr.imm is not None]
        if imm:
            x, P, mu = imm_predict_batch(
                np.stack([tr.imm.x for tr in imm]),
                np.stack([tr.imm.P for tr in imm]),
                np.stack([tr.imm.mu for tr in imm]),
                dt,
                self._imm_cfg,
            )
            for n, tr in enumerate(imm):
                tr.imm = ImmState(x[n], P[n], mu[n])
            self._prime(imm, x, P, mu)
        for tr in trs:
            if tr.imm is None:
                q = self.cfg.q_accel_pedestrian if tr.cls == ObjectClass.PEDESTRIAN else self.cfg.q_accel
                tr.x, tr.P = cv_predict(tr.x, tr.P, dt, q)

    def _prime(self, trs: list[_Track], x, P, mu) -> None:
        """Fill the combined-state cache of IMM tracks (their new x, P, mu) with one batched call."""
        ms, Cs = imm_combine_batch(x, P, mu, self._imm_cfg.v_min)
        for n, tr in enumerate(trs):
            tr._comb = (tr.imm, (ms[n], Cs[n]))

    def _compatible(self, a: ObjectClass, b: ObjectClass) -> bool:
        return a == b or frozenset((a.name, b.name)) in self._compat

    def _vote(self, tr: _Track, v: np.ndarray | None) -> None:
        if v is not None:
            p = np.full(len(VOTE_CLASSES), 1 / len(VOTE_CLASSES)) if tr.post is None else tr.post
            tr.post = vote_posterior(p, v, self.cfg.vote_eps, self.cfg.vote_floor)

    def _gated(self, tr: _Track, b: Box3D) -> bool:
        return (
            tr.post is not None
            and b.cls in VOTE_CLASSES
            and tr.post[VOTE_CLASSES.index(b.cls)] < self.cfg.vote_gate_min
        )

    def _cam_birth(self, b: Box3D, v: np.ndarray | None) -> bool:
        return (
            v is not None and b.score >= self.cfg.score_low and bool(v[1] >= self.cfg.vote_birth)
        )  # NaN is False

    def _cls(self, tr: _Track) -> ObjectClass:
        """Published class: posterior argmax among classes compatible with the detector class (ties keep it)."""
        if tr.post is None:
            return tr.cls
        ok = [c for c in VOTE_CLASSES if self._compatible(tr.cls, c)]
        return max(ok, key=lambda c: (tr.post[VOTE_CLASSES.index(c)], c == tr.cls)) if ok else tr.cls

    def update_boxes(
        self, t: float, boxes: Sequence[Box3D], ego: EgoState, votes: Sequence[np.ndarray] | None = None
    ) -> None:
        """votes: one (3,) array per box (vote_vehicle, vote_person, vote_thermal), NaN = no evidence."""
        cfg = self.cfg
        if cfg.filter == "imm":
            return self._update_boxes_imm(t, boxes, ego, votes)
        if votes is not None:
            votes = [v for b, v in zip(boxes, votes, strict=True) if math.hypot(b.x, b.y) <= cfg.max_range]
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
                if not self._compatible(tr.cls, b.cls) or (votes is not None and self._gated(tr, b)):
                    cost[i, j] = _INCOMPATIBLE
        matches, unmatched_tracks, unmatched_dets = assign(cost, cfg.gate_chi2)

        for i, j in matches:
            tr = self._tracks[i]
            tr.x, tr.P, _ = update_position(tr.x, tr.P, xy[j], R)
            tr.blend(boxes[j], yaws[j], cfg.alpha_size)
            tr.score = boxes[j].score
            tr.hits.append(True)
            tr.misses = 0
            tr.confirmed = tr.confirmed or sum(tr.hits) >= cfg.confirm_m
            if votes is not None:
                self._vote(tr, votes[j])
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
            if boxes[j].score >= cfg.min_score or (votes is not None and self._cam_birth(boxes[j], votes[j])):
                tr = _Track(self._next_id, boxes[j], xy[j], yaws[j], cfg)
                if votes is not None:
                    self._vote(tr, votes[j])
                self._tracks.append(tr)
                self._next_id += 1

    def _make_imm_track(self, tid: int, box: Box3D, xy: np.ndarray, yaw: float) -> _Track:
        tr = _Track(tid, box, xy, yaw, self.cfg)
        tr.v_min = self._imm_cfg.v_min
        if tr.cls != ObjectClass.PEDESTRIAN:
            x = np.array([xy[0], xy[1], box.z, 0.0, yaw, 0.0, 0.0])
            sig = [self.cfg.init_sigma_pos] * 2 + [0.5, self.cfg.init_sigma_vel, 0.3, 0.5, 2.0]
            tr.imm = ImmState(
                np.tile(x, (3, 1)), np.tile(np.diag(np.square(sig)), (3, 1, 1)), np.full(3, 1 / 3)
            )
        return tr

    def _hit_imm(self, tr: _Track, box: Box3D, xy: np.ndarray, yaw: float, t: float) -> None:
        self._hit_many([(tr, box, xy, yaw)], t)

    def _hit_many(self, hits: list[tuple[_Track, Box3D, np.ndarray, float]], t: float) -> None:
        cfg = self.cfg
        R = np.eye(2) * cfg.sigma_lidar_pos**2
        imm = [h for h in hits if h[0].imm is not None]
        for tr, _, xy, _ in hits:
            if tr.imm is None:
                tr.x, tr.P, _ = update_position(tr.x, tr.P, xy, R)
        if imm:  # one batched update for every IMM track hit this scan
            z = np.array([self._box_z(tr, xy, yaw) for tr, _, xy, yaw in imm])
            H = np.zeros((3, 7))
            H[0, 0] = H[1, 1] = H[2, 4] = 1.0
            Rm = np.diag([cfg.sigma_lidar_pos**2] * 2 + [cfg.sigma_yaw**2])
            x, P, mu = imm_update_batch(
                np.stack([h[0].imm.x for h in imm]),
                np.stack([h[0].imm.P for h in imm]),
                np.stack([h[0].imm.mu for h in imm]),
                z,
                H,
                Rm,
                wrap=(2,),
            )
            for n, (tr, *_) in enumerate(imm):
                tr.imm = ImmState(x[n], P[n], mu[n])
            self._prime([h[0] for h in imm], x, P, mu)
        for tr, box, _, yaw in hits:
            tr.blend(box, yaw, cfg.alpha_size)
            if tr.imm is not None:
                tr.yaw = float(tr._combined()[0][4])
            tr.score = 0.7 * tr.score + 0.3 * box.score
            tr.hits.append(True)
            tr.misses = 0
            tr.last_hit_t = t
            tr.confirmed = tr.confirmed or sum(tr.hits) >= cfg.confirm_m

    def _update_boxes_imm(
        self, t: float, boxes: Sequence[Box3D], ego: EgoState, votes: Sequence[np.ndarray] | None = None
    ) -> None:
        cfg = self.cfg
        vmap = None if votes is None else {id(b): v for b, v in zip(boxes, votes, strict=True)}
        boxes = [b for b in boxes if math.hypot(b.x, b.y) <= cfg.max_range and b.score >= cfg.score_low]
        # a camera-confirmed low-score box is treated as a high-score one
        is_hi = lambda b: b.score >= cfg.min_score or (vmap is not None and self._cam_birth(b, vmap[id(b)]))
        hi = [b for b in boxes if is_hi(b)]
        lo = [b for b in boxes if not is_hi(b)]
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
            ut, ub = list(dict.fromkeys(tr.cls for tr in trs)), list(dict.fromkeys(b.cls for b in bs))
            ok = np.array([[self._compatible(a, b) for b in ub] for a in ut], dtype=bool).reshape(
                len(ut), len(ub)
            )
            ia, ib = [ut.index(tr.cls) for tr in trs], [ub.index(b.cls) for b in bs]
            c[~ok[np.ix_(ia, ib)]] = _INCOMPATIBLE
            if vmap is not None:
                for i, tr in enumerate(trs):
                    for j, b in enumerate(bs):
                        if self._gated(tr, b):
                            c[i, j] = _INCOMPATIBLE
            return c

        xy_hi, yaw_hi = project(hi)
        xy_lo, yaw_lo = project(lo)
        cost_lo = costs(self._tracks, lo, xy_lo)
        for i, tr in enumerate(self._tracks):
            if not tr.confirmed:  # tentative tracks never match low-score boxes
                cost_lo[i] = _INCOMPATIBLE
        c_hi = costs(self._tracks, hi, xy_hi)
        tent = [i for i, tr in enumerate(self._tracks) if not tr.confirmed]
        c_conf = c_hi.copy()
        c_conf[tent] = (
            _INCOMPATIBLE  # confirmed tracks pick their boxes first: a clutter-born tentative track must not steal one
        )
        m_hi, m_lo, unmatched = assign_two_stage(c_conf, cost_lo, cfg.gate_chi2, 0.5 * cfg.gate_chi2)
        # a true box just outside its own track's gate (1 % at gate_chi2) must not birth a duplicate:
        # confirmed tracks hit on the previous scan take leftover boxes inside a wider gate
        used = {j for _, j in m_hi}
        free = [j for j in range(len(hi)) if j not in used]
        cand = [i for i in unmatched if self._tracks[i].confirmed and self._tracks[i].misses == 0]
        if cand and free:
            c = costs([self._tracks[i] for i in cand], [hi[j] for j in free], xy_hi[free])
            extra, _, _ = assign(c, 4 * cfg.gate_chi2)
            m_hi += [(cand[a], free[b]) for a, b in extra]
            hit = {cand[a] for a, _ in extra}
            unmatched = [i for i in unmatched if i not in hit]
        used = {j for _, j in m_hi}
        free = [j for j in range(len(hi)) if j not in used]
        left = [i for i in tent if i in unmatched]
        if left and free:  # tentative tracks take what the confirmed ones left
            m_t, _, _ = assign(c_hi[np.ix_(left, free)], cfg.gate_chi2)
            m_hi += [(left[a], free[b]) for a, b in m_t]
            hit = {left[a] for a, _ in m_t}
            unmatched = [i for i in unmatched if i not in hit]
        hits = [(self._tracks[i], hi[j], xy_hi[j], yaw_hi[j]) for i, j in m_hi] + [
            (self._tracks[i], lo[j], xy_lo[j], yaw_lo[j]) for i, j in m_lo
        ]
        self._hit_many(hits, t)
        if vmap is not None:
            for tr, b, _, _ in hits:
                self._vote(tr, vmap[id(b)])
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
            if vmap is not None:
                self._vote(tr, vmap[id(hi[j])])
            self._tracks.append(tr)

    def _box_z(self, tr: _Track, xy: np.ndarray, yaw: float) -> np.ndarray:
        """Box measurement [x, y, yaw] for an IMM track; first flips a reversed track to its forward heading."""
        if tr._combined()[0][3] < -1.0:
            F = np.diag([1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0])
            x = tr.imm.x * np.array([1, 1, 1, -1, 1, 1, -1])
            x[:, 4] = wrap_angle(x[:, 4] + math.pi)
            tr.imm = ImmState(x, F @ tr.imm.P @ F, tr.imm.mu)
        ref = tr._combined()[0][4]
        d = wrap_angle(yaw - ref)
        if abs(d) > math.pi / 2:  # box yaw has a 180 degree ambiguity
            d = wrap_angle(d + math.pi)
        return np.array([xy[0], xy[1], ref + d])

    def _update_radar_imm(self, dets: Sequence[RadarDetection], ego: EgoState, ego_cov) -> None:
        cfg = self.cfg
        max_alt = math.radians(cfg.radar_max_altitude_deg)
        groups: dict[int, list[tuple]] = {}
        pos = np.array([tr.pos for tr in self._tracks])  # gating only reads: updates come after the loop
        cov = np.array([tr.pos_cov for tr in self._tracks])
        cand = []  # (det, ext, sensor_w, world pos, R) of every return that can be associated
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
            cand.append((det, ext, sw, pw, Rp))
        if not cand:
            return
        pws, Rps = np.array([c[3] for c in cand]), np.array([c[4] for c in cand])
        costs = mahalanobis_cost(pos, cov, pws, Rps)  # (tracks, returns)
        for d, (det, ext, sw, pw, Rp) in enumerate(cand):
            cost = costs[:, d]
            k = int(np.argmin(cost))
            if cost[k] > cfg.gate_chi2:  # radar never births: an unmatched return is dropped
                continue
            tr, rr = self._tracks[k], compensated_range_rate(det, ext, ego)
            if tr.imm is None:  # pedestrian: 4-state CV EKF
                try:
                    tr.x, tr.P, _ = update_radar(tr.x, tr.P, rr, sw, cfg.sigma_radar_rr**2)
                except ValueError:
                    pass
                pos[k], cov[k] = tr.pos, tr.pos_cov  # pedestrian state moved mid-loop
                costs[:, d + 1 :] = mahalanobis_cost(pos, cov, pws[d + 1 :], Rps[d + 1 :])
                continue
            x, P = tr._combined()
            try:
                J = radar_jacobian7(x, sw)
            except ValueError:  # track within 0.5 m of the radar
                continue
            S = float((J @ P @ J.T)[0, 0]) + cfg.sigma_radar_rr**2
            if (rr - radar_h7(x, sw)) ** 2 > cfg.radar_rr_gate**2 * S:
                continue
            groups.setdefault(k, []).append((rr, sw, det, ext))
        if not groups:
            return
        ks, zs, Rs, hs, Hs = [], [], [], [], []
        for k, g in groups.items():
            tr, sw = self._tracks[k], g[0][1]
            det0, ext0 = g[0][2:]
            x = tr._combined()[0]
            J = radar_jacobian7(x, sw)
            R = cfg.sigma_radar_rr**2
            if ego_cov is not None:  # ego (x, y, psi[, r]) error: R += Je S Je' (r variance 0 for a 3x3 S)
                S4 = np.zeros((4, 4))
                S4[: len(ego_cov), : len(ego_cov)] = ego_cov
                Je = radar_ego_jacobian(J, ext0, det0, ego)
                R += float((Je @ S4 @ Je.T)[0, 0])
            try:
                h, H = [[radar_h7(m, sw)] for m in tr.imm.x], [radar_jacobian7(m, sw) for m in tr.imm.x]
            except ValueError:  # one model's position is within 0.5 m of the radar
                continue
            ks.append(k), hs.append(h), Hs.append(H), Rs.append([[R]])
            zs.append([float(np.mean([r[0] for r in g]))])  # several returns on one track: one update
        if not ks:
            return
        trs = [self._tracks[k] for k in ks]
        x, P, mu = imm_update_batch(
            np.stack([tr.imm.x for tr in trs]),
            np.stack([tr.imm.P for tr in trs]),
            np.stack([tr.imm.mu for tr in trs]),
            np.array(zs),
            np.array(Hs),
            np.array(Rs),
            h=np.array(hs),
        )
        for n, tr in enumerate(trs):
            tr.imm = ImmState(x[n], P[n], mu[n])
        self._prime(trs, x, P, mu)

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
            x = tr._combined()[0]
            w, a = float(x[5]), float(x[6])
            c, s = math.cos(x[4]), math.sin(x[4])
            vx, vy, ax, ay = float(x[3] * c), float(x[3] * s), a * c, a * s
        return ObjectState(
            id=tr.id,
            cls=self._cls(tr),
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
                x, P = tr._combined()
                x = x.copy()
                x[4] = tr.yaw
                mu = tr.imm.mu.copy()
            out.append(TrackDetail(obj, x, P, mu, tr.score, tr.misses > 0))
        return out
