from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

from hybrid_av.types import ConstraintSpec

if TYPE_CHECKING:
    from hybrid_av.mpc.controller import MPCConfig, Reference
    from hybrid_av.mpc.corridor import ResampledObject
    from hybrid_av.types import ObjectState

G = 9.81
log = logging.getLogger(__name__)


def friction_rows(x_bar: np.ndarray, mu: float, cfg: MPCConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """|coef_k . x_k + offset_k| <= bound_k + s_f,k for k = 1..N, linearising vx*r about x_bar."""
    vx, r = x_bar[1:, 0], x_bar[1:, 2]
    coef = np.zeros((len(vx), 6))
    coef[:, 0], coef[:, 2] = r, vx
    return coef, -vx * r, np.full(len(vx), cfg.friction_margin * mu * G)


def _support(n: np.ndarray, yaw: float, length: float, width: float) -> float:
    t = np.array([np.cos(yaw), np.sin(yaw)])
    return 0.5 * length * abs(n @ t) + 0.5 * width * abs(n @ np.array([-t[1], t[0]]))


def obstacle_halfplanes(
    x_bar: np.ndarray,
    obstacles: Sequence[ObjectState],
    ego_length: float,
    ego_width: float,
    cfg: MPCConfig,
    dt: float,
) -> np.ndarray:
    """Rows [a, b, c] with a*X + b*Y <= c + s_o; unused slots are [0, 0, 1]."""
    N = len(x_bar) - 1
    H = np.tile([0.0, 0.0, 1.0], (N, cfg.max_obstacles, 1))
    near = sorted(obstacles, key=lambda o: np.hypot(o.x - x_bar[0, 3], o.y - x_bar[0, 4]))
    for j, o in enumerate(near[: cfg.max_obstacles]):
        for k in range(1, N + 1):
            p = np.array([o.x + o.vx * k * dt, o.y + o.vy * k * dt])
            d = x_bar[k, 3:5] - p
            dist = np.hypot(*d)
            n = d / dist if dist > 1e-6 else np.array([np.cos(o.yaw), np.sin(o.yaw)])
            clearance = (
                _support(n, o.yaw, o.length, o.width)
                + _support(n, x_bar[k, 5], ego_length, ego_width)
                + cfg.obstacle_margin
            )
            H[k - 1, j] = [-n[0], -n[1], -n @ p - clearance]
    return H


_EXTEND = (
    30.0  # m, straight extension of the reference (yield overlap test only); an object past it gets no yield
)
_GRID = 0.25  # m, spacing of the overlap search along the reference; s_a is conservative by less than this
_KEEP_RANGE = 4.0  # m, lateral distance of the object box from the reference that still earns a keep spec


def _overlap(c, psi, length, width, obj_xy, obj_yaw, obj_len, obj_width) -> np.ndarray:
    """Separating-axis overlap of ego boxes (centres c (M, 2), heading psi (M,)) with one box."""
    d = c - obj_xy
    tx, ty = np.cos(psi), np.sin(psi)
    ox, oy = np.cos(obj_yaw), np.sin(obj_yaw)
    hit = np.ones(len(c), bool)
    for ax, ay in (
        (tx, ty),
        (-ty, tx),
        (np.full_like(tx, ox), np.full_like(tx, oy)),
        (np.full_like(tx, -oy), np.full_like(tx, ox)),
    ):
        r_ego = 0.5 * length * np.abs(ax * tx + ay * ty) + 0.5 * width * np.abs(-ax * ty + ay * tx)
        r_obj = 0.5 * obj_len * np.abs(ax * ox + ay * oy) + 0.5 * obj_width * np.abs(-ax * oy + ay * ox)
        hit &= np.abs(d[:, 0] * ax + d[:, 1] * ay) <= r_ego + r_obj
    return hit


def _grid(ref: Reference) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """s, xy (M, 2), heading psi (M,) on a fine grid along the reference extended straight past its end."""
    s_end = ref.s[-1]
    g = np.arange(ref.s[0], s_end + _EXTEND, _GRID)
    within = g <= s_end
    xy = np.empty((len(g), 2))
    psi = np.full(len(g), ref.psi[-1])
    if within.any() and s_end > ref.s[0]:
        xy[within, 0] = np.interp(g[within], ref.s, ref.x)
        xy[within, 1] = np.interp(g[within], ref.s, ref.y)
        psi[within] = np.interp(g[within], ref.s, ref.psi)
    else:  # standstill reference: every point is the start
        xy[within] = (ref.x[0], ref.y[0])
        psi[within] = ref.psi[0]
    out = ~within
    t = np.column_stack([np.cos(ref.psi[-1]), np.sin(ref.psi[-1])])
    xy[out] = np.array([ref.x[-1], ref.y[-1]]) + (g[out] - s_end)[:, None] * t
    return g, xy, psi, np.column_stack([-np.sin(psi), np.cos(psi)])


def specs_from_reference(
    ref: Reference,
    objects: Sequence[ObjectState],
    t_nodes: np.ndarray,
    cfg: MPCConfig,
    ego_length: float,
    ego_width: float,
) -> list[ConstraintSpec]:
    """Route-mode decisions from the reference alone: yield if the constant-velocity object meets the ego path,
    keep_left / keep_right if it passes within _KEEP_RANGE of it, nothing otherwise. Object positions are those
    of the observation (t_nodes[0] - dt) moved at constant velocity, as in obstacle_halfplanes."""
    g, xy, psi, nrm = _grid(ref)
    N = len(t_nodes)
    tau = (t_nodes - t_nodes[0]) + cfg.dt
    t_rel = t_nodes - t_nodes[0]
    specs: list[ConstraintSpec] = []
    near = sorted(objects, key=lambda o: np.hypot(o.x - ref.x[0], o.y - ref.y[0]))
    for o in near[: cfg.max_obstacles]:
        i0 = int(np.argmin(np.hypot(xy[:, 0] - o.x, xy[:, 1] - o.y)))
        v_along = o.vx * np.cos(psi[i0]) + o.vy * np.sin(psi[i0])
        if g[i0] < ref.s[0] and v_along <= 0.0:
            continue  # behind the ego and not catching up
        hits, s_star, lat, near_rows = [], [], [], []
        for i in range(N):
            p = np.array([o.x + o.vx * tau[i], o.y + o.vy * tau[i]])
            hit = _overlap(
                xy,
                psi,
                ego_length,
                ego_width,
                p,
                o.yaw,
                o.length + 2 * cfg.obstacle_margin,
                o.width + 2 * cfg.obstacle_margin,
            )
            if hit.any():
                j = int(np.argmax(hit))
                hits.append(i)
                s_star.append(g[max(j - 1, 0)])
            j = int(np.argmin(np.hypot(xy[:, 0] - p[0], xy[:, 1] - p[1])))
            d = float((p - xy[j]) @ nrm[j])
            edge = abs(d) - _support(nrm[j], o.yaw, o.length, o.width)
            # a keep row must be satisfied by the reference itself (edge >= ego half-width + margin), else it would push
            # the ego sideways off its own path. Only an object alongside the real reference (not its straight extension)
            # earns one: a keep row reads the normal at ego node k with the object's absolute position, so a far object
            # would steer the ego sideways
            if 0.5 * ego_width + cfg.obstacle_margin - 1e-9 <= edge < _KEEP_RANGE and g[j] <= ref.s[-1]:
                near_rows.append(i)
                lat.append(d)
        if hits:
            specs.append(ConstraintSpec(o.id, 0, "yield", float(min(s_star)), 0.0, float(t_rel[max(hits)])))
        elif near_rows:
            kind = "keep_right" if np.mean(lat) > 0 else "keep_left"
            specs.append(
                ConstraintSpec(o.id, 0, kind, 0.0, float(t_rel[min(near_rows)]), float(t_rel[max(near_rows)]))
            )
    return specs


def _spec_object(sp, i, by_id, pred, dt, t_rel, k):
    """(centre (2,), yaw, length, width, radius) of the object a spec refers to at row i (ref node k), or None.
    A predicted hypothesis wins over the constant-velocity track."""
    r = pred.get(sp.track_id)
    if r is not None and sp.hypothesis < len(r.prob):
        h = sp.hypothesis
        ra = None if r.radius_across is None else r.radius_across[h, k]
        return np.array([r.x[h, k], r.y[h, k]]), r.psi[h, k], r.size[0], r.size[1], (r.radius[h, k], ra)
    o = by_id.get(sp.track_id)
    if o is None:
        return None
    tau = t_rel[i] + dt
    return np.array([o.x + o.vx * tau, o.y + o.vy * tau]), o.yaw, o.length, o.width, (0.0, None)


def _clearance(sp, ref, by_id, pred, dt, t_rel) -> float:
    """Smallest ego-reference to object centre distance over the spec's window; 0 (most critical) if the object is unknown."""
    d = [
        np.hypot(*(o[0] - [ref.x[i + 1], ref.y[i + 1]]))
        for i in range(len(t_rel))
        if sp.t_from - 1e-9 <= t_rel[i] <= sp.t_to + 1e-9
        and (o := _spec_object(sp, i, by_id, pred, dt, t_rel, i + 1)) is not None
    ]
    return min(d) if d else 0.0


def _time_to_conflict(sp, ref, t_rel) -> float:
    """Seconds until the reference reaches a yield spec's stop point s_a (past the horizon: at the last speed); a keep
    spec's t_from (when its window opens), so a car alongside now outranks a yield further ahead."""
    if sp.kind != "yield":
        return sp.t_from
    if sp.s_a <= ref.s[-1]:
        return float(np.interp(sp.s_a, ref.s[1:], t_rel))
    return float(t_rel[-1] + (sp.s_a - ref.s[-1]) / max(ref.v[-1], 0.1))


def select_specs(
    specs, ref, predictions, J, spec_prob_min, objects=(), t_rel=None, dt=0.05
) -> list[ConstraintSpec]:
    """The specs that get a slot, in slot order (slot j holds the j-th result). A hypothesis under spec_prob_min
    is dropped; with more than J left, the J kept are those with the smallest time-to-conflict along the reference
    (a yield: when the reference reaches s_a; a keep: its t_from), then the smallest clearance, then the earlier t_from, in
    their given order, and the number dropped is logged. Clearance is the centre distance between the reference and the
    object over the spec's window: it ignores footprint and kind. spec_rows and the controller's yield_slots both
    read this, so they cannot disagree about which slot holds which spec."""
    by_id = {o.id: o for o in objects}
    pred = {r.track_id: r for r in predictions}
    kept = [
        sp
        for sp in specs
        if not (
            (r := pred.get(sp.track_id)) is not None
            and sp.hypothesis < len(r.prob)
            and r.prob[sp.hypothesis] < spec_prob_min
        )
    ]
    if len(kept) > J:
        rank = sorted(
            kept,
            key=lambda sp: (
                _time_to_conflict(sp, ref, t_rel),
                _clearance(sp, ref, by_id, pred, dt, t_rel),
                sp.t_from,
            ),
        )[:J]
        log.info("spec_rows: dropped %d of %d specs for lack of slots", len(kept) - J, len(kept))
        kept = [sp for sp in kept if any(sp is r for r in rank)]
    return kept


def spec_rows(
    specs: Sequence[ConstraintSpec],
    ref: Reference,
    objects: Sequence[ObjectState],
    t0: float,
    t_nodes: np.ndarray,
    ego_length: float,
    ego_width: float,
    cfg: MPCConfig,
    predictions: Sequence[ResampledObject] = (),
) -> np.ndarray:
    """(N, J, 3) rows [a, b, c], a*X + b*Y <= c + slack, unused [0, 0, 1]. Slot j holds the j-th kept spec. Reads the
    reference and the objects only, never the previous plan; row i belongs to reference node i + 1. predictions
    (resample_predictions on all N + 1 node times, indexed by node: k = i + 1) give each hypothesis its own position; a
    hypothesis under cfg.spec_prob_min gets no slot. With more specs than slots the J with the smallest clearance
    are kept (time-to-conflict first, see select_specs), in their given order, and the number dropped is logged."""
    N, J = len(t_nodes), cfg.max_obstacles
    H = np.tile([0.0, 0.0, 1.0], (N, J, 1))
    by_id = {o.id: o for o in objects}
    pred = {r.track_id: r for r in predictions}
    t_rel = t_nodes - t0
    kept = select_specs(specs, ref, predictions, J, cfg.spec_prob_min, objects, t_rel, cfg.dt)
    for j, sp in enumerate(kept):
        for i in range(N):
            if not (sp.t_from - 1e-9 <= t_rel[i] <= sp.t_to + 1e-9):
                continue
            k = i + 1
            t = np.array([np.cos(ref.psi[k]), np.sin(ref.psi[k])])
            if sp.kind == "yield":
                H[i, j] = [t[0], t[1], t @ np.array([ref.x[k], ref.y[k]]) + sp.s_a - ref.s[k]]
                continue
            o = _spec_object(sp, i, by_id, pred, cfg.dt, t_rel, k)
            if o is not None:
                p, yaw, length, width, (radius, across) = o
                n = np.array([-t[1], t[0]])
                if across is not None:  # support of the ellipse (along the object heading, across it) on n
                    radius = np.hypot(
                        radius * (n @ [np.cos(yaw), np.sin(yaw)]), across * (n @ [-np.sin(yaw), np.cos(yaw)])
                    )
                D = _support(n, yaw, length, width) + radius + 0.5 * ego_width + cfg.obstacle_margin
                if sp.kind == "keep_right":
                    H[i, j] = [n[0], n[1], n @ p - D]
                else:
                    H[i, j] = [-n[0], -n[1], -(n @ p + D)]
    return H
