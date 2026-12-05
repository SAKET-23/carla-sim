"""Lane-aligned hypotheses (topics/prediction.md 4.2): lane following, junction branches, lane changes."""

import functools
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from hybrid_av.prediction.pedestrian import RoadEdge
from hybrid_av.prediction.physics import PhysicsConfig
from hybrid_av.types import Hypothesis, TrackDetail

_PHYS = PhysicsConfig()  # default for lane_hypotheses(physics=...): the profile shares the physics tau_a
_MARGIN = 1.0  # m beyond the half lane width that still counts as matched
_MAX_HEADING = np.radians(30.0)
_DECEL_CLIP = 3.0  # m/s^2, deceleration beyond this adds nothing to the junction re-weighting
_FOLLOW = ("successor", "junction")
_TOP = 3
_NSIGMA = 1.0  # offset evidence must beat this many tracker sigmas (PRD-03)


@dataclass(frozen=True, slots=True)
class LanePredConfig:
    t_conv: float = 2.0
    t_lc: float = 3.0
    max_sequences: int = 6
    p_drop: float = 0.05
    yaw_gain: float = 16.487840647179368  # PRD-03 fit; junction branch score exp(yaw_gain * clip(yaw_rate) * turn sign), PRD-03 fits
    yaw_clip: float = 0.5
    decel_gain: float = (
        0.5632238350670069  # junction branch score adds decel_gain * decel * |turn|, PRD-03 fits
    )
    r0: float = 0.8  # r_L(t) = r0 + r_slope t, PRD-04 fits
    r_slope: float = 1.6
    r0_across: float = 1.2  # across-lane semi-axis r0_across + r_slope_across t, PRD-04 fits
    r_slope_across: float = 0.05
    w: tuple[float, float, float, float] = (
        -2.861312728133725,
        0.0,
        8.29924389903395,
        1.1414148319927737,
    )  # logistic weights, PRD-03 fit


def _match(graph, p: np.ndarray, psi: float, near: tuple[int, int] | None = None) -> int:
    """The heading-compatible segment closest to p. graph.nearest_segment(x, y, psi) breaks the heading tie between
    parallel lanes by index, so a car drifting toward its marking was matched to the neighbour lane (PRD-03)."""
    sid, closest = near or (graph.nearest_segment(p[0], p[1], psi), graph.nearest_segment(p[0], p[1]))
    if closest != sid and abs(_wrap(psi - _project(graph.segments[closest].center, p)[2])) <= _MAX_HEADING:
        return closest
    return sid


def lane_change_features(
    half_width: float, d0: float, rate: float, sign: float
) -> tuple[float, float, float]:
    """(lateral speed toward the neighbour, offset toward it over half width, urgency u = 1 / max(TTL, 0.1 s)).
    Offset counts only while the car moves toward the marking: a wobble back to the centre is not a cut-in (PRD-03)."""
    toward, toward_rate = sign * d0, sign * rate
    if toward_rate <= 0:
        toward = min(toward, 0.0)
    dist = half_width - toward  # to the marking
    u = 1.0 / max(dist / toward_rate, 0.1) if toward_rate > 0 else 0.0
    return toward_rate, toward / half_width, u


def branch_weights(turns, yaw_rate: float, decel: float, cfg: LanePredConfig) -> np.ndarray:
    """Junction branch shares: exp(yaw_gain clip(yaw_rate) turn + decel_gain clip(decel) |turn|), normalised."""
    turns = np.asarray(turns, float)
    z = cfg.yaw_gain * np.clip(yaw_rate, -cfg.yaw_clip, cfg.yaw_clip) * turns + cfg.decel_gain * np.clip(
        decel, 0.0, _DECEL_CLIP
    ) * np.abs(turns)
    w = np.exp(z)
    return w / w.sum()


def _wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def _project(c: np.ndarray, p: np.ndarray):
    """Closest point of polyline c to p: (arc length, signed offset (left +), tangent heading)."""
    a, ab = c[:-1], np.diff(c, axis=0)
    ap = p - a
    t = np.clip(np.einsum("ij,ij->i", ap, ab) / np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-12), 0.0, 1.0)
    r = ap - t[:, None] * ab
    i = int(np.argmin(np.einsum("ij,ij->i", r, r)))
    cross = ab[i, 0] * ap[i, 1] - ab[i, 1] * ap[i, 0]
    arc = float(np.hypot(ab[:i, 0], ab[:i, 1]).sum() + t[i] * np.hypot(*ab[i]))
    return arc, float(np.sign(cross) * np.hypot(*r[i])), float(np.arctan2(ab[i, 1], ab[i, 0]))


def _cache(graph) -> dict:
    """Per-graph lane data reused across ticks (the graph is static): piece arrays, lengths, chain geometry."""
    return graph.__dict__.setdefault("_lane_cache", {})


def _pieces(graph, sid: int):
    """(a, ab, |ab|^2, arc length before each piece, KD-tree on piece midpoints, half the longest piece)."""
    key = ("pieces", sid)
    c = _cache(graph)
    if key not in c:
        ctr = graph.segments[sid].center
        a, ab = ctr[:-1], np.diff(ctr, axis=0)
        ln = np.hypot(ab[:, 0], ab[:, 1])
        c[key] = (
            a,
            ab,
            np.maximum((ab * ab).sum(1), 1e-12),
            np.concatenate([[0.0], np.cumsum(ln)]),
            cKDTree(a + 0.5 * ab),
            0.5 * float(ln.max()),
        )
    return c[key]


def project_batch(graph, sids: np.ndarray, pts: np.ndarray):
    """`_project(segments[sids[k]].center, pts[k])` for all k at once: (arc, offset, heading) arrays and the (N, 2)
    vectors from the closest centre-line point to pts. Per point only
    the pieces whose midpoint is within the nearest midpoint's distance + 2 half-pieces can be nearest, so only those
    are measured (the same argmin as over all pieces)."""
    arc, off, head, resid = (
        np.empty(len(pts)),
        np.empty(len(pts)),
        np.empty(len(pts)),
        np.empty((len(pts), 2)),
    )
    for sid in np.unique(sids):
        idx = np.flatnonzero(sids == sid)
        a, ab, ab2, cum, tree, half = _pieces(graph, int(sid))
        P = pts[idx]
        cand = tree.query_ball_point(P, tree.query(P)[0] + 2 * half + 1e-9)
        width = max(map(len, cand))
        ci = np.zeros((len(idx), width), int)  # padded with the first candidate, masked out below
        pad = np.zeros((len(idx), width), bool)
        for k, c in enumerate(cand):
            ci[k, : len(c)], ci[k, len(c) :], pad[k, : len(c)] = np.sort(c), min(c), True
        abc = ab[ci]
        ap = P[:, None, :] - a[ci]
        t = np.clip((ap * abc).sum(2) / ab2[ci], 0.0, 1.0)
        r = ap - t[..., None] * abc
        d2 = (r * r).sum(2)
        d2[~pad] = np.inf
        j = np.argmin(d2, axis=1)
        rows = np.arange(len(idx))
        i = ci[rows, j]
        abi, api, ri = ab[i], ap[rows, j], r[rows, j]
        cross = abi[:, 0] * api[:, 1] - abi[:, 1] * api[:, 0]
        arc[idx] = cum[i] + t[rows, j] * np.hypot(abi[:, 0], abi[:, 1])
        off[idx] = np.sign(cross) * np.hypot(ri[:, 0], ri[:, 1])
        head[idx] = np.arctan2(abi[:, 1], abi[:, 0])
        resid[idx] = ri
    return arc, off, head, resid


def prematch(graph, xy: np.ndarray, psi: np.ndarray, by_psi: np.ndarray, closest: np.ndarray):
    """Batched `_match` + `_project` + the lane-eligibility test of `lane_hypotheses`: (sid, s0, d0, head) arrays and a
    bool mask of objects that can have lane hypotheses."""
    sid = by_psi.copy()
    alt = np.flatnonzero(closest != by_psi)
    if len(alt):
        hc = project_batch(graph, closest[alt], xy[alt])[2]
        sid[alt] = np.where(np.abs(_wrap(psi[alt] - hc)) <= _MAX_HEADING, closest[alt], by_psi[alt])
    s0, d0, head, _ = project_batch(graph, sid, xy)
    segs = [graph.segments[i] for i in sid.tolist()]
    ok = (
        np.array([g.lane_type == "driving" for g in segs])
        & (np.abs(d0) <= np.array([g.width[0] for g in segs]) / 2 + _MARGIN)
        & (np.abs(_wrap(psi - head)) <= _MAX_HEADING)
    )
    return sid, s0, d0, head, ok


def _seg_len(graph, sid: int) -> float:
    key = ("len", sid)
    c = _cache(graph)
    if key not in c:
        c[key] = float(np.hypot(*np.diff(graph.segments[sid].center, axis=0).T).sum())
    return c[key]


def _chains(graph, sid: int, s0: float, length: float, limit: int) -> list[list[int]]:
    """Depth-first successor chains from sid, long enough to cover `length` m beyond arc length s0."""
    out: list[list[int]] = []

    def go(chain, covered):
        if len(out) >= limit:
            return
        nxt = [v for _, v, d in graph.graph.out_edges(chain[-1], data=True) if d["kind"] in _FOLLOW]
        if covered >= length or not nxt:
            out.append(chain)
            return
        for v in nxt:
            go(chain + [v], covered + _seg_len(graph, v))

    go([sid], _seg_len(graph, sid) - s0)
    return out


def _polyline(graph, chain: list[int]) -> np.ndarray:
    pts = np.concatenate([graph.segments[i].center for i in chain])
    keep = np.concatenate([[True], np.hypot(*np.diff(pts, axis=0).T) > 1e-6])
    return pts[keep]


def _speed_profile(v0: float, a0: float, vmax: float, tau_a: float, steps: int, dt: float) -> np.ndarray:
    decay = [float(d) for d in np.exp(-np.arange(steps) * dt / tau_a)]
    s, v, acc = [0.0], v0, 0.0
    for k in range(steps):
        v_new = min(max(v + a0 * decay[k] * dt, 0.0), vmax)
        acc += 0.5 * (v + v_new) * dt
        s.append(acc)
        v = v_new
    return np.array(s)


def _chain_geom(graph, chain: list[int]):
    """(polyline, cumulative arc length, unwrapped heading per vertex) of a successor chain, cached per graph."""
    key = ("chain", tuple(chain))
    c = _cache(graph)
    if key not in c:
        poly = _polyline(graph, chain)
        cum = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(poly, axis=0).T))])
        head = np.unwrap(np.arctan2(*np.diff(poly, axis=0).T[::-1]))
        c[key] = (poly, cum, np.concatenate([head, head[-1:]]))
    return c[key]


def _path(
    poly: np.ndarray,
    s0: float,
    s: np.ndarray,
    d0: float,
    rate: float,
    t0: float,
    tdrift: float,
    T: float,
    dt: float,
    geom=None,
):
    """Samples along poly at arc length s0 + s with lateral offset (d0 + rate min(t, tdrift)) (1 - smoothstep((t - t0) / T)).
    geom = (cum, head) of poly when the caller cached it."""
    if geom is None:
        cum = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(poly, axis=0).T))])
        head = np.unwrap(np.arctan2(*np.diff(poly, axis=0).T[::-1]))
        head = np.concatenate([head, head[-1:]])
    else:
        cum, head = geom
    sa = np.minimum(s0 + s, cum[-1])
    x, y = np.interp(sa, cum, poly[:, 0]), np.interp(sa, cum, poly[:, 1])
    psi = np.interp(sa, cum[:-1].tolist() + [cum[-1]], head)
    u = np.clip((np.arange(len(s)) * dt - t0) / T, 0.0, 1.0)
    d = (d0 + rate * np.minimum(np.arange(len(s)) * dt, tdrift)) * (1 - u * u * (3 - 2 * u))
    return x - d * np.sin(psi), y + d * np.cos(psi), psi


def lane_hypotheses(
    detail: TrackDetail,
    graph,
    cfg: LanePredConfig,
    steps: int = 30,
    dt: float = 0.1,
    physics: PhysicsConfig = _PHYS,
    near: tuple[int, int] | None = None,
    pre: tuple[int, float, float, float] | None = None,
) -> list[Hypothesis]:
    """near = (heading-compatible nearest segment, nearest segment) when the caller batched graph.nearest_segments.
    pre = (segment, arc length, offset, heading) when the caller batched `prematch`, which also did the eligibility test."""
    o = detail.obj
    v = float(np.hypot(o.vx, o.vy))
    if v < _PHYS.v_stationary:
        return []  # a stopped object is the physics hypothesis's job
    p = np.array([o.x, o.y])
    psi = float(np.arctan2(o.vy, o.vx)) if v > 1.0 else o.yaw
    if pre is None:
        sid = _match(graph, p, psi, near)
        seg = graph.segments[sid]
        s0, d0, head = _project(seg.center, p)
        if (
            seg.lane_type != "driving"
            or abs(d0) > seg.width[0] / 2 + _MARGIN
            or abs(_wrap(psi - head)) > _MAX_HEADING
        ):
            return []
    else:
        sid, s0, d0, head = pre
        seg = graph.segments[sid]
    a0 = o.ax * np.cos(psi) + o.ay * np.sin(psi)
    vmax = max(1.1 * seg.speed_limit, v)
    length = vmax * steps * dt + 10.0
    n = np.array([-np.sin(head), np.cos(head)])
    rate = float(np.array([o.vx, o.vy]) @ n)
    # _NSIGMA sigma of the tracker's lateral position: only an offset beyond the noise counts (PRD-03; a coasting track has a
    # large sigma and so no lane-change evidence)
    sd_d = float(np.sqrt(max(n @ detail.P[:2, :2] @ n, 0.0)))
    prof = _speed_profile(v, a0, vmax, physics.tau_a, steps, dt)
    radius = cfg.r0 + cfg.r_slope * np.arange(steps + 1) * dt
    across = np.minimum(cfg.r0_across + cfg.r_slope_across * np.arange(steps + 1) * dt, radius)

    def hypo(chain, start, d, r, t0, tdrift, T):
        poly, cum, hd = _chain_geom(graph, chain)
        s_start = _project(poly, p)[0] if start else 0.0
        x, y, ps = _path(poly, s_start, prof, d, r, t0, tdrift, T, dt, (cum, hd))
        turn = float(_wrap(ps[-1] - ps[0]))
        return Hypothesis(1.0, x, y, ps, radius, across), (np.sign(turn) if abs(turn) > 0.2 else 0.0)

    # same-lane branches share 1 - sum(p_lc), so a lane change can exceed 0.5 (PRD-03's bar)
    scored: list[tuple[float, Hypothesis]] = []
    same = [
        hypo(c, True, d0, rate, 0.0, np.inf, cfg.t_conv)
        for c in _chains(graph, sid, s0, length, cfg.max_sequences)
    ]
    keep_share = branch_weights([turn for _, turn in same], o.yaw_rate, -a0, cfg)
    for kind, allowed, sign in (
        ("lane_change_left", seg.change_left, 1.0),
        ("lane_change_right", seg.change_right, -1.0),
    ):
        if not allowed:
            continue
        for _, nb, ed in graph.graph.out_edges(sid, data=True):
            if ed["kind"] != kind:
                continue
            nseg = graph.segments[nb]
            ns0, nd0, _ = _project(nseg.center, p)
            toward_rate, toward_n, u = lane_change_features(
                seg.width[0] / 2, d0 - sign * _NSIGMA * sd_d, rate, sign
            )
            dist = seg.width[0] / 2 - sign * d0  # to the marking
            w = cfg.w
            p_lc = 1.0 / (1.0 + np.exp(-(w[0] + w[1] * toward_rate + w[2] * toward_n + w[3] * u)))
            t0 = 0.0 if dist <= 0 else (dist / toward_rate if toward_rate > 0 else np.inf)
            lc = [
                hypo(c, True, nd0, rate, t0, t0, cfg.t_lc)
                for c in _chains(graph, nb, ns0, length, cfg.max_sequences)
            ]
            scored += [(float(p_lc) / len(lc), h) for h, _ in lc]
    lane_keep = max(1.0 - sum(sc for sc, _ in scored), 0.0)
    scored += [(lane_keep * float(w), h) for w, (h, _) in zip(keep_share, same)]
    total = sum(sc for sc, _ in scored)
    keep = sorted(((sc / total, h) for sc, h in scored if sc / total >= cfg.p_drop), key=lambda t: -t[0])[
        :_TOP
    ]
    z = sum(sc for sc, _ in keep)
    return [Hypothesis(sc / z, h.x, h.y, h.psi, h.radius, h.radius_across) for sc, h in keep]


def road_edge_from_graph(graph, known: dict | None = None, resid: dict | None = None) -> RoadEdge:
    """known: {(x, y): nearest segment id} the caller already batched; resid: {(x, y): vector from the point to its
    closest centre-line point} when `project_batch` did the projection too. Drivable area = union of lane widths: distance and direction to the nearest lane centre line."""

    @functools.lru_cache(maxsize=256)  # distance and normal ask for the same point
    def nearest(x, y):
        seg = graph.segments[known[x, y] if known and (x, y) in known else graph.nearest_segment(x, y)]
        if resid and (x, y) in resid:
            return resid[x, y], float(seg.width[0]) / 2
        c, p = seg.center, np.array([x, y])
        a, ab = c[:-1], np.diff(c, axis=0)
        t = np.clip(((p - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-12), 0.0, 1.0)
        q = a + t[:, None] * ab
        i = int(np.argmin(np.hypot(*(q - p).T)))
        return q[i] - p, float(seg.width[0]) / 2

    def distance(x, y):
        d, half = nearest(x, y)
        return max(float(np.hypot(*d)) - half, 0.0)

    def normal(x, y):
        d, _ = nearest(x, y)
        n = float(np.hypot(*d))
        return (float(d[0] / n), float(d[1] / n)) if n > 1e-9 else (0.0, 0.0)

    return RoadEdge(distance, normal)
