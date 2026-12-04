"""Lane-aligned hypotheses (topics/prediction.md 4.2): lane following, junction branches, lane changes."""

from dataclasses import dataclass

import numpy as np

from hybrid_av.prediction.pedestrian import RoadEdge
from hybrid_av.prediction.physics import PhysicsConfig
from hybrid_av.types import Hypothesis, TrackDetail

_PHYS = PhysicsConfig()  # default for lane_hypotheses(physics=...): the profile shares the physics tau_a
_MARGIN = 1.0  # m beyond the half lane width that still counts as matched
_MAX_HEADING = np.radians(30.0)
_R0, _R_SLOPE = 0.3, 0.4  # r_L(t) = r0 + c t, tuned in PRD-04
_FOLLOW = ("successor", "junction")
_TOP = 3


@dataclass(frozen=True, slots=True)
class LanePredConfig:
    t_conv: float = 2.0
    t_lc: float = 3.0
    max_sequences: int = 6
    p_drop: float = 0.05
    yaw_gain: float = 2.0  # junction branch score exp(yaw_gain * clip(yaw_rate) * turn sign), PRD-03 fits
    yaw_clip: float = 0.5
    w: tuple[float, float, float, float] = (
        -3.0,
        1.0,
        1.0,
        0.5,
    )  # logistic weights: placeholders, PRD-03 fits them


def _wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def _project(c: np.ndarray, p: np.ndarray):
    """Closest point of polyline c to p: (arc length, signed offset (left +), tangent heading)."""
    a, ab = c[:-1], np.diff(c, axis=0)
    ln2 = np.maximum((ab * ab).sum(1), 1e-12)
    t = np.clip(((p - a) * ab).sum(1) / ln2, 0.0, 1.0)
    d = np.hypot(*(a + t[:, None] * ab - p).T)
    i = int(np.argmin(d))
    seg = np.hypot(*ab[i])
    cum = np.concatenate([[0.0], np.cumsum(np.hypot(*ab.T))])
    cross = ab[i, 0] * (p - a[i])[1] - ab[i, 1] * (p - a[i])[0]
    return cum[i] + t[i] * seg, float(np.sign(cross) * d[i]), float(np.arctan2(ab[i, 1], ab[i, 0]))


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
            c = graph.segments[v].center
            go(chain + [v], covered + float(np.hypot(*np.diff(c, axis=0).T).sum()))

    first = graph.segments[sid].center
    go([sid], float(np.hypot(*np.diff(first, axis=0).T).sum()) - s0)
    return out


def _polyline(graph, chain: list[int]) -> np.ndarray:
    pts = np.concatenate([graph.segments[i].center for i in chain])
    keep = np.concatenate([[True], np.hypot(*np.diff(pts, axis=0).T) > 1e-6])
    return pts[keep]


def _speed_profile(v0: float, a0: float, vmax: float, tau_a: float, steps: int, dt: float) -> np.ndarray:
    s = np.zeros(steps + 1)
    v = v0
    for k in range(steps):
        v_new = float(np.clip(v + a0 * np.exp(-k * dt / tau_a) * dt, 0.0, vmax))
        s[k + 1] = s[k] + 0.5 * (v + v_new) * dt
        v = v_new
    return s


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
):
    """Samples along poly at arc length s0 + s with lateral offset (d0 + rate min(t, tdrift)) (1 - smoothstep((t - t0) / T))."""
    cum = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(poly, axis=0).T))])
    head = np.unwrap(np.arctan2(*np.diff(poly, axis=0).T[::-1]))
    head = np.concatenate([head, head[-1:]])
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
) -> list[Hypothesis]:
    o = detail.obj
    v = float(np.hypot(o.vx, o.vy))
    if v < _PHYS.v_stationary:
        return []  # a stopped object is the physics hypothesis's job
    p = np.array([o.x, o.y])
    psi = float(np.arctan2(o.vy, o.vx)) if v > 1.0 else o.yaw
    sid = graph.nearest_segment(o.x, o.y, psi)
    seg = graph.segments[sid]
    s0, d0, head = _project(seg.center, p)
    if (
        seg.lane_type != "driving"
        or abs(d0) > seg.width[0] / 2 + _MARGIN
        or abs(_wrap(psi - head)) > _MAX_HEADING
    ):
        return []
    a0 = o.ax * np.cos(psi) + o.ay * np.sin(psi)
    vmax = max(1.1 * seg.speed_limit, v)
    length = vmax * steps * dt + 10.0
    n = np.array([-np.sin(head), np.cos(head)])
    rate = float(np.array([o.vx, o.vy]) @ n)
    prof = _speed_profile(v, a0, vmax, physics.tau_a, steps, dt)
    radius = _R0 + _R_SLOPE * np.arange(steps + 1) * dt

    def hypo(chain, start, d, r, t0, tdrift, T):
        poly = _polyline(graph, chain)
        s_start = _project(poly, p)[0] if start else 0.0
        x, y, ps = _path(poly, s_start, prof, d, r, t0, tdrift, T, dt)
        turn = float(_wrap(ps[-1] - ps[0]))
        return Hypothesis(1.0, x, y, ps, radius), (np.sign(turn) if abs(turn) > 0.2 else 0.0)

    # same-lane branches share 1 - sum(p_lc), so a lane change can exceed 0.5 (PRD-03's bar)
    scored: list[tuple[float, Hypothesis]] = []
    same = [
        hypo(c, True, d0, rate, 0.0, np.inf, cfg.t_conv)
        for c in _chains(graph, sid, s0, length, cfg.max_sequences)
    ]
    wgt = np.array(
        [np.exp(cfg.yaw_gain * np.clip(o.yaw_rate, -cfg.yaw_clip, cfg.yaw_clip) * turn) for _, turn in same]
    )
    keep_share = wgt / wgt.sum()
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
            toward, toward_rate = sign * d0, sign * rate
            dist = seg.width[0] / 2 - toward  # to the marking
            u = 1.0 / max(dist / toward_rate, 0.1) if toward_rate > 0 else 0.0
            w = cfg.w
            p_lc = 1.0 / (
                1.0 + np.exp(-(w[0] + w[1] * toward_rate + w[2] * toward / (seg.width[0] / 2) + w[3] * u))
            )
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
    return [Hypothesis(sc / z, h.x, h.y, h.psi, h.radius) for sc, h in keep]


def road_edge_from_graph(graph) -> RoadEdge:
    """Drivable area = union of lane widths: distance and direction to the nearest lane centre line."""

    def nearest(x, y):
        seg = graph.segments[graph.nearest_segment(x, y)]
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
