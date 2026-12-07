"""Frenet lattice (planning-3 task 2): sampled quintic/quartic candidates, rejection rules, cost, per-object decisions.

Split from ``frenet.py`` (the conversion) so that file stays small. Conventions fixed here:
- the corridor bounds the CG: lane half width minus ``corridor_margin``, widened by one lane width each side when
  ``Maneuver.allow_leave_lane`` (that flag is also what makes the neighbouring lanes' centres candidate end offsets);
  ``LocalTrajectory.d_left/d_right`` are the bounds minus the trajectory's own offset d(t), signed along its left normal;
- a ``ConstraintSpec``'s ``s_a`` and the conflict zones are arc length along the candidate's path, CG at 0 (first point);
- the costmap array is indexed ``[row = y cell, col = x cell]``, cell (0, 0) corner at ``origin``, lethal = ``cfg.lethal``;
- the ego box is centred on the CG (as the MPC's obstacle rows treat it).
"""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from hybrid_av.planning.frenet import cartesian_to_frenet, frenet_to_cartesian_arrays, quartic, quintic
from hybrid_av.planning.world_model import WorldModel
from hybrid_av.types import ConstraintSpec, LocalTrajectory, Maneuver
from hybrid_av.vehicle.params import VehicleParams

G = 9.81
REASONS = (
    "ok",
    "off_route",
    "reverse",
    "overspeed",
    "curvature",
    "accel",
    "friction",
    "corridor",
    "costmap",
    "overlap",
    "stop_point",
)


@dataclass(frozen=True, slots=True)
class LatticeConfig:
    horizon_s: float = 4.0
    dt: float = 0.1
    d_offsets: tuple[float, ...] = (
        -1.0,
        -0.5,
        0.0,
        0.5,
        1.0,
    )  # plus +-lane width when the maneuver allows leaving
    T_set: tuple[float, ...] = (2.0, 3.0, 4.0)
    v_fracs: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0)
    headway_s: float = 1.8
    d_follow0: float = 5.0  # following target: s_lead - (d_follow0 + headway * v_lead), bumper to bumper
    kappa_max: float = 0.2
    a_brake_max: float = 4.5
    a_max: float = 2.5
    fric_margin: float = 0.85
    hysteresis: float = 0.10
    w_jerk: float = 0.05
    w_time: float = 0.1
    w_d: float = 0.3
    w_v: float = 0.5
    w_cost: float = 1.0
    w_obj: float = 0.2
    w_gap: float = 1.0  # squared distance to the stop point / following target at the end of the horizon
    obstacle_margin: float = 1.0
    corridor_margin: float = 0.2  # unvalidated: P3-E8 needs the MPC (A9/A10)
    prob_min: float = 0.15
    a_comfort: float = 3.0
    go_margin_s: float = 1.0
    lethal: int = 254


def _pv(c: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Horner evaluation of ascending coefficients c (C, n) at x (C, K)."""
    out = np.broadcast_to(c[:, -1:], x.shape).copy()
    for i in range(c.shape[1] - 2, -1, -1):
        out = out * x + c[:, i : i + 1]
    return out


def _hold_eval(c: np.ndarray, T: np.ndarray, t: np.ndarray):
    """Position, velocity, acceleration, jerk of polynomials c (C, 6) on t; held at constant velocity after T."""
    tau = np.minimum(t[None], T[:, None])
    d1 = c[:, 1:] * np.arange(1, 6)
    d2 = d1[:, 1:] * np.arange(1, 5)
    d3 = d2[:, 1:] * np.arange(1, 4)
    vT = _pv(d1, T[:, None])
    return (
        _pv(c, tau) + vT * (t[None] - tau),
        _pv(d1, tau),
        _pv(d2, tau),
        _pv(d3, tau) * (t[None] < T[:, None]),
    )


def _box_overlap(ex, ey, epsi, he, ox, oy, opsi, ho) -> np.ndarray:
    """Separating-axis overlap of oriented boxes (half length, half width); every argument broadcasts to one shape."""
    shape = np.broadcast_shapes(*(np.shape(a) for a in (ex, ey, epsi, ox, oy, opsi, he[0], ho[0])))
    b = lambda a: np.broadcast_to(a, shape)
    dx, dy = b(ox) - b(ex), b(oy) - b(ey)
    reach = np.hypot(*he) + b(np.hypot(*ho))
    out = np.zeros(shape, bool)
    i = np.nonzero(dx * dx + dy * dy < reach**2)
    if not i[0].size:
        return out
    dx, dy = dx[i], dy[i]
    ce, se, co, so = np.cos(b(epsi)[i]), np.sin(b(epsi)[i]), np.cos(b(opsi)[i]), np.sin(b(opsi)[i])
    hel, hew, hol, how = he[0], he[1], b(ho[0])[i], b(ho[1])[i]
    sep = np.zeros(dx.shape, bool)
    for ax, ay in ((ce, se), (-se, ce), (co, so), (-so, co)):
        sup_e = hel * np.abs(ce * ax + se * ay) + hew * np.abs(-se * ax + ce * ay)
        sup_o = hol * np.abs(co * ax + so * ay) + how * np.abs(-so * ax + co * ay)
        sep |= np.abs(dx * ax + dy * ay) > sup_e + sup_o
    out[i] = ~sep
    return out


class FrenetPlanner:
    def __init__(self, params: VehicleParams, cfg: LatticeConfig = LatticeConfig()) -> None:
        self.params, self.cfg = params, cfg
        self.reset()

    def reset(self) -> None:
        self._prev_key = None
        self._prev_dec: dict[tuple[int, int], str] = {}
        self.no_solution_count = 0
        self.last: SimpleNamespace | None = None  # arrays of the last candidate set (plots, tests)

    # -- helpers ---------------------------------------------------------------------------------------------

    def _bounds(self, world: WorldModel, maneuver: Maneuver, s: np.ndarray):
        lw = world.plan.route.sample(s)["lane_width"]
        ext = lw if maneuver.allow_leave_lane else 0.0
        half = lw / 2 - self.cfg.corridor_margin
        left, right = half + ext, -half - ext  # left, right bound of the CG offset
        if maneuver.target_lane != world.lane:
            # lane change: plan.route is the target lane's frame and the corridor also covers the lane being left
            e = world.ego
            d0 = world.plan.route.project(e.x, e.y).lateral
            left, right = np.maximum(left, d0 + half), np.minimum(right, d0 - half)
        return left, right

    def _hyps(self, world: WorldModel, K: int):
        ki = np.minimum(np.arange(K), 30)
        for p in world.predictions:
            for h, hyp in enumerate(p.hypotheses):
                if hyp.prob >= self.cfg.prob_min:
                    r = hyp.radius[ki]
                    ho = (
                        p.size[0] / 2 + self.cfg.obstacle_margin + r,
                        p.size[1] / 2 + self.cfg.obstacle_margin + r,
                    )
                    yield p, h, hyp, hyp.x[ki], hyp.y[ki], hyp.psi[ki], ho

    def _lead(self, world: WorldModel, s0: float, lw: float, ego_len: float):
        """(s_lead_cg(t), v_lead(t), half length) of the nearest in-lane object ahead on the 31-point prediction, or None."""
        route, best = world.plan.route, None
        for p, _, hyp, ox, oy, _, _ in self._hyps(world, 31):
            p0 = route.project(ox[0], oy[0])
            if abs(p0.lateral) < lw / 2 + 0.5 and p0.s > s0 and (best is None or p0.s < best[0]):
                best = (p0.s, p, hyp)
        if best is None:
            return None
        p, hyp = best[1], best[2]
        s = np.array([route.project(x, y).s for x, y in zip(hyp.x, hyp.y, strict=True)])
        v = np.gradient(s, 0.1)
        return s, v, p.size[0] / 2

    def _candidates(self, world: WorldModel, maneuver: Maneuver, st, t: np.ndarray, lw: float):
        cfg, v0 = self.cfg, max(world.ego.vx, 0.0)
        Ds = sorted({*cfg.d_offsets, *((lw, -lw) if maneuver.allow_leave_lane else ())}, reverse=True)
        lat = [(quintic(st.d, st.d_dot, st.d_ddot, D, 0.0, 0.0, T), T, D) for D in Ds for T in cfg.T_set]
        vt, lon = maneuver.v_target, []  # (coeffs, T, label)
        for T in cfg.T_set:
            for f in cfg.v_fracs:
                lon.append(
                    (np.append(quartic(st.s, st.s_dot, st.s_ddot, f * vt, 0.0, T), 0.0), T, ("speed", f, T))
                )
        if maneuver.s_stop is not None:
            Ts = list(cfg.T_set)
            if v0 > 1.0 and maneuver.s_stop - st.s > 0.5:
                Ts.append(float(np.clip(2 * (maneuver.s_stop - st.s) / v0, 1.0, cfg.horizon_s)))
            lon += [
                (quintic(st.s, st.s_dot, st.s_ddot, maneuver.s_stop, 0.0, 0.0, T), T, ("stop", T)) for T in Ts
            ]
        lead = None if maneuver.allow_leave_lane else self._lead(world, st.s, lw, self.params.length)
        if lead is not None:
            sl, vl, hl = lead
            for T in cfg.T_set:
                k = T / 0.1
                s_t = sl[-1] + (k - 30) * 0.1 * vl[-1] if k > 30 else np.interp(k, np.arange(31), sl)
                v_t = vl[min(round(k), 30)]
                goal = s_t - (hl + self.params.length / 2 + cfg.d_follow0 + cfg.headway_s * v_t)
                lon.append((quintic(st.s, st.s_dot, st.s_ddot, goal, v_t, 0.0, T), T, ("follow", T)))
        li, oi = np.repeat(np.arange(len(lat)), len(lon)), np.tile(np.arange(len(lon)), len(lat))
        latc, latT, latD = (np.array([x[i] for x in lat]) for i in range(3))
        lonc, lonT = np.array([x[0] for x in lon]), np.array([x[1] for x in lon])
        keys = [(float(latD[i]), float(latT[i]), lon[j][2]) for i, j in zip(li, oi, strict=True)]
        return latc[li], latT[li], latD[li], lonc[oi], lonT[oi], keys

    def _trajectory(self, world, maneuver, t0, t, cart, d, status, cost, specs) -> LocalTrajectory:
        s_route = np.asarray(cart["s_route"])
        left, right = self._bounds(world, maneuver, s_route)
        return LocalTrajectory(
            t, cart["x"], cart["y"], cart["psi"], cart["v"], cart["kappa"], cart["a"], status, float(cost), t0,
            left - d, right - d, tuple(specs),
        )  # fmt: skip

    # -- public ----------------------------------------------------------------------------------------------

    def stop_trajectory(self, world: WorldModel, t0: float) -> LocalTrajectory:
        """Brake in lane at the comfortable (friction-capped) deceleration; status "stop"."""
        cfg, ego = self.cfg, world.ego
        t = np.arange(round(cfg.horizon_s / cfg.dt) + 1) * cfg.dt
        v0 = max(ego.vx, 0.0)
        st = cartesian_to_frenet(world.plan.route, ego.x, ego.y, ego.psi, v0, ego.ax, 0.0)
        ac = min(cfg.a_comfort, cfg.fric_margin * world.mu_est * G)
        tt = np.minimum(t, v0 / ac)
        s = st.s + v0 * tt - 0.5 * ac * tt**2
        v = v0 - ac * tt
        cart = frenet_to_cartesian_arrays(
            world.plan.route, s, v, np.where(t < v0 / ac, -ac, 0.0), np.full_like(t, st.d), 0.0, 0.0
        )
        cart["s_route"] = s
        m = Maneuver("stop", 0, 0.0, None)
        return self._trajectory(world, m, t0, t, cart, np.full_like(t, st.d), "stop", np.inf, ())

    def plan(self, world: WorldModel, maneuver: Maneuver, t0: float, d_pref: float = 0.0) -> LocalTrajectory:
        cfg, route, ego, P = self.cfg, world.plan.route, world.ego, self.params
        K = round(cfg.horizon_s / cfg.dt) + 1
        t = np.arange(K) * cfg.dt
        v0 = max(ego.vx, 0.0)
        st = cartesian_to_frenet(
            route, ego.x, ego.y, ego.psi, v0, ego.ax, ego.r / ego.vx if ego.vx > 0.5 else 0.0
        )
        lw = float(route.sample(np.array([st.s]))["lane_width"][0])
        latc, latT, latD, lonc, lonT, keys = self._candidates(world, maneuver, st, t, lw)
        s, s1, s2, s3 = _hold_eval(lonc, lonT, t)
        d, d1, d2, d3 = _hold_eval(latc, latT, t)
        ok_route = (s <= route.length).all(1)
        cart = frenet_to_cartesian_arrays(route, np.minimum(s, route.length), s1, s2, d, d1, d2)
        mug = cfg.fric_margin * world.mu_est * G
        a_lon, lat_acc = cart["a"][:, 1:], cart["lat_acc"][:, 1:]
        left, right = self._bounds(world, maneuver, np.minimum(s, route.length))
        he = (P.length / 2, P.width / 2)
        # footprint overlap / proximity with predictions, same time step
        overlap, prox = np.zeros(s.shape[0], bool), np.zeros(s.shape[0])
        for _, _, hyp, ox, oy, opsi, ho in self._hyps(world, K):
            overlap |= _box_overlap(cart["x"], cart["y"], cart["psi"], he, ox, oy, opsi, ho).any(1)
            prox += hyp.prob * (1.0 / np.maximum(np.hypot(cart["x"] - ox, cart["y"] - oy), 2.0)).sum(1)
        cm_cost, cm_lethal = np.zeros(s.shape[0]), np.zeros(s.shape[0], bool)
        if world.costmap is not None:
            cm = world.costmap
            c, sn = np.cos(cart["psi"]), np.sin(cart["psi"])
            # CG (index 0, also gives the cost) plus the box perimeter at <= one cell spacing, so a cone beside the car is seen
            nl, nw = int(np.ceil(P.length / cm.res)), int(np.ceil(P.width / cm.res))
            ul, uw = np.linspace(-he[0], he[0], nl + 1), np.linspace(-he[1], he[1], nw + 1)
            rim = np.concatenate(
                [np.stack([ul, np.full_like(ul, sgn * he[1])], 1) for sgn in (-1, 1)]
                + [np.stack([np.full_like(uw, sgn * he[0]), uw], 1) for sgn in (-1, 1)]
            )
            pts = np.concatenate([np.zeros((1, 2)), rim])
            px = cart["x"][..., None] + pts[:, 0] * c[..., None] - pts[:, 1] * sn[..., None]
            py = cart["y"][..., None] + pts[:, 0] * sn[..., None] + pts[:, 1] * c[..., None]
            col = np.floor((px - cm.origin[0]) / cm.res).astype(int)
            row = np.floor((py - cm.origin[1]) / cm.res).astype(int)
            inside = (col >= 0) & (col < cm.cost.shape[1]) & (row >= 0) & (row < cm.cost.shape[0])
            val = np.where(
                inside,
                cm.cost[np.clip(row, 0, cm.cost.shape[0] - 1), np.clip(col, 0, cm.cost.shape[1] - 1)],
                0,
            )
            cm_lethal = (val >= cfg.lethal).any((1, 2))
            cm_cost = val[..., 0].sum(1) / 254.0
        vcap = max(1.05 * maneuver.v_target, v0) + 0.3
        d0 = st.d
        rules = [  # (reason, mask), first match wins
            ("off_route", ~ok_route | ~np.isfinite(cart["x"]).all(1)),
            ("reverse", (s1 < -0.05).any(1)),
            ("overspeed", (cart["v"] > vcap).any(1)),
            ("curvature", (np.abs(cart["kappa"][:, 1:]) > cfg.kappa_max).any(1)),
            ("accel", ((a_lon > cfg.a_max + 1e-6) | (a_lon < -min(cfg.a_brake_max, mug) - 1e-6)).any(1)),
            ("friction", (np.hypot(a_lon, lat_acc) > mug + 1e-6).any(1)),
            ("corridor", ((d > np.maximum(left, d0) + 1e-6) | (d < np.minimum(right, d0) - 1e-6)).any(1)),
            ("costmap", cm_lethal),
            ("overlap", overlap),
            ("stop_point", self._bad_stop(maneuver, s, cart["v"], world.mu_est)),
        ]
        reason = np.zeros(s.shape[0], int)
        for name, m in rules:
            reason = np.where((reason == 0) & m, REASONS.index(name), reason)
        alive = reason == 0
        self.last = SimpleNamespace(
            x=cart["x"], y=cart["y"], reason=reason, chosen=None, keys=keys, cost=None
        )
        if not alive.any():
            self.no_solution_count += 1
            self._prev_key, self._prev_dec = None, {}
            return self.stop_trajectory(world, t0)
        # cost
        cost = (
            cfg.w_jerk * ((s3**2 + d3**2).sum(1) * cfg.dt)
            + cfg.w_time * (latT + lonT) / 2
            + cfg.w_d * (latD - d_pref) ** 2  # d_pref: the policy's delta_y, the cost centre
            + cfg.w_v * (cart["v"][:, -1] - maneuver.v_target) ** 2
            + cfg.w_cost * cm_cost
            + cfg.w_obj * prox
        )
        if maneuver.s_stop is not None:
            cost += cfg.w_gap * (s[:, -1] - maneuver.s_stop) ** 2
        lead = None if maneuver.allow_leave_lane else self._lead(world, st.s, lw, P.length)
        if lead is not None:
            sl, vl, hl = lead
            goal = sl[-1] + 10 * 0.1 * vl[-1] - (hl + P.length / 2 + cfg.d_follow0 + cfg.headway_s * vl[-1])
            cost += cfg.w_gap * (s[:, -1] - goal) ** 2
        cost = np.where(alive, cost, np.inf)
        if self._prev_key is not None:
            cost = np.where([k == self._prev_key for k in keys], cost * (1 - cfg.hysteresis), cost)
        order = np.argsort(cost, kind="stable")[: int(alive.sum())]
        # planning-3 step 4: the previous decision per (track, hypothesis) earns the bonus too (once per candidate);
        # candidates are decided in cost order until none left can beat the best allowed effective cost
        chosen, best, dec = None, np.inf, None
        for c in order[:30]:
            if cost[c] * (1 - cfg.hysteresis) >= best:
                break
            dm = self._decide(world, t, cart, d, s[c, -1], c, lw)
            shared = self._prev_dec.keys() & dm[1].keys()  # new objects neither grant nor block the bonus
            same = bool(shared) and all(dm[1][k][0] == self._prev_dec[k] for k in shared)
            eff = cost[c] * ((1 - cfg.hysteresis) if same and keys[c] != self._prev_key else 1.0)
            if eff < best and self._allowed(dm, v0, world.mu_est):
                chosen, best, dec = int(c), eff, dm
        if chosen is None:
            chosen = int(order[0])
            dec = self._decide(world, t, cart, d, s[chosen, -1], chosen, lw)
        specs, decmap = dec
        self._prev_key, self._prev_dec = keys[chosen], {k: v[0] for k, v in decmap.items()}
        self.last.chosen, self.last.cost = int(chosen), cost
        out = {k: v[chosen] for k, v in cart.items()}
        out["s_route"] = s[chosen]
        return self._trajectory(world, maneuver, t0, t, out, d[chosen], "ok", cost[chosen], specs)

    def _bad_stop(self, maneuver: Maneuver, s, v, mu):
        """Candidates that pass the stop point, or end too fast to still stop comfortably before it."""
        if maneuver.s_stop is None:
            return np.zeros(len(s), bool)
        ac = min(self.cfg.a_comfort, self.cfg.fric_margin * mu * G)
        return (s.max(1) > maneuver.s_stop + 0.05) | (
            v[:, -1] ** 2 / (2 * ac) > maneuver.s_stop - s[:, -1] + 0.05
        )

    # -- decisions -------------------------------------------------------------------------------------------

    def _decide(self, world, t, cart, d, s_end, c, lw):
        """(specs, {(track, hyp): (decision, info)}) of candidate c against every hypothesis with prob >= prob_min."""
        route, P = world.plan.route, self.params
        K = len(t)
        he = (P.length / 2, P.width / 2)
        x, y, psi = cart["x"][c], cart["y"][c], cart["psi"][c]
        # the path the ego would sweep if it kept its final offset: candidate points, then the route at offset d_end
        se = np.minimum(s_end + 0.5 * np.arange(1, 121), route.length)
        r = route.sample(se)
        px = np.concatenate([x, r["x"] - d[c, -1] * np.sin(r["psi"])])
        py = np.concatenate([y, r["y"] + d[c, -1] * np.cos(r["psi"])])
        ppsi = np.concatenate([psi, r["psi"]])
        arcs = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(px), np.diff(py)))])
        specs, decmap = [], {}
        for p, h, hyp, ox, oy, opsi, ho in self._hyps(world, K):
            ov = _box_overlap(px[:, None], py[:, None], ppsi[:, None], he, ox[None], oy[None], opsi[None], ho)
            if ov.any():
                ks = np.flatnonzero(ov.any(0))
                lo = np.where(ov, arcs[:, None], np.inf).min(0)[ks]
                hi = np.where(ov, arcs[:, None], -np.inf).max(0)[ks]
                if (arcs[ks] > hi).all():
                    s_b = hi.max()
                    ahead = np.flatnonzero(arcs[:K] >= s_b)
                    t_exit = t[ahead[0]] if ahead.size else np.inf
                    decmap[(p.track_id, h)] = ("go", {"t_a": t[ks.min()], "t_exit": t_exit})
                else:
                    s_a = float(lo.min())
                    decmap[(p.track_id, h)] = ("yield", {"s_a": s_a})
                    specs.append(ConstraintSpec(p.track_id, h, "yield", s_a, 0.0, float(t[ks.max()])))
                continue
            near = _box_overlap(x, y, psi, he, ox, oy, opsi, (ho[0] + lw, ho[1] + lw))
            if near.any():
                ks = np.flatnonzero(near)
                k = ks[np.argmin(np.hypot(x[ks] - ox[ks], y[ks] - oy[ks]))]
                left_of_ego = (ox[k] - x[k]) * -np.sin(psi[k]) + (oy[k] - y[k]) * np.cos(psi[k]) > 0
                kind = "keep_right" if left_of_ego else "keep_left"
                decmap[(p.track_id, h)] = (kind, {})
                specs.append(ConstraintSpec(p.track_id, h, kind, 0.0, float(t[ks.min()]), float(t[ks.max()])))
        return specs, decmap

    def _allowed(self, dec, v0: float, mu: float) -> bool:
        ac = min(self.cfg.a_comfort, self.cfg.fric_margin * mu * G)
        for key, (now, info) in dec[1].items():
            prev = self._prev_dec.get(key)
            if prev == "yield" and now == "go" and info["t_a"] - info["t_exit"] < self.cfg.go_margin_s:
                return False
            if prev == "go" and now == "yield" and v0**2 / (2 * ac) > info["s_a"]:
                return False
        return True
