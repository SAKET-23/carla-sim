"""Tier 2: behaviour state machine and gap check (planning-2 tasks 1-2).

`step(world, t)` returns the `Maneuver` for the lattice. States are an ordered list of `(name, entry_fn)` checked top to
bottom; an entry fn also continues its own state. Lane geometry for lane changes comes from the `LaneGraph` given to the
planner (without a graph there are no legal lane changes). Supervisor requests (TOR, MRM) are keyword arguments of `step`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Literal

import numpy as np

from hybrid_av.planning.global_planner import GlobalPlanner
from hybrid_av.planning.lane_graph import LaneGraph
from hybrid_av.planning.route import Route, RouteBuilder
from hybrid_av.planning.world_model import WorldModel
from hybrid_av.types import EgoState, LanePlan, Maneuver, PredictedObject, TrafficLightState

G = 9.81
DT = 0.1  # s, spacing of the 31 prediction points
_T31 = np.arange(31) * DT
ORDER = (
    "MRM_PULLOVER",
    "TOR_FALLBACK",
    "STOP_FOR_SIGNAL",
    "YIELD",
    "UNPROTECTED_TURN",
    "CONSTRUCTION_BYPASS",
    "OVERTAKE",
    "LANE_CHANGE",
    "LANE_FOLLOW",
)


@dataclass(frozen=True, slots=True)
class BehaviorConfig:
    gap_rule: Literal["simple", "rss"] = "rss"
    t_react: float = 1.0  # s
    a_brake: float = 3.0  # m/s2, `simple` rule only
    d_min: float = 5.0  # m
    headway: float = 1.8  # s
    slow_lead_frac: float = 0.7
    slow_lead_s: float = 5.0
    dwell: dict[str, float] = (
        field(  # s a state is held after entry (LANE_CHANGE: abort is barred after crossing instead)
            default_factory=lambda: {
                "YIELD": 1.0,
                "UNPROTECTED_TURN": 1.0,
                "CONSTRUCTION_BYPASS": 3.0,
                "OVERTAKE": 3.0,
            }
        )
    )
    # proposed defaults, fixed by P2-E2 (not run yet: X0 task 5 is not merged)
    a_accel_max: float = 2.0  # RSS
    b_min: float = 3.0
    b_max: float = 6.0
    prob_min: float = 0.15
    t_cross: float = 2.0  # s from now to the lane line, the gap check instant
    ego_length: float = 4.7
    follow_gain: float = 0.3  # 1/s, speed correction per metre of gap error behind a lead
    a_comfort: float = 2.0  # m/s2, same as ReferenceConfig.a_lon_comfort (yellow rule)
    stop_sign_dwell_s: float = 2.0
    zone_len: float = 10.0  # m, conflict zone behind the junction entry
    a_start: float = 2.0  # m/s2, ego restart acceleration for the crossing time
    yield_range: float = 60.0
    yield_margin: float = 1.0  # s
    turn_margin: float = 1.5  # s
    done_lat: float = 0.3  # m
    done_s: float = 0.5
    overtake_speed: float = 2.0  # m/s, a lead slower than this is overtaken
    static_speed: float = 0.5
    trigger_s: float = (
        3.0  # overtake/bypass when the gap to the obstacle is below max(trigger_min, v * trigger_s)
    )
    trigger_min: float = 15.0
    return_m: float = 30.0  # free road wanted past the obstacle
    return_gap: float = 5.0  # m clear of the obstacle before returning
    row_gap: float = (
        10.0  # m: static objects this close behind each other in one lane form one row, passed as a whole
    )
    v_pass_min: float = 5.0
    mrm_decel: float = 3.0
    mrm_mu_frac: float = 0.7
    tor_scale: float = 0.8
    bypass_margin_s: float = 3.0


# --- helpers ------------------------------------------------------------------------------------------------


def rss_gap_required(
    v_rear, v_front, t_react=1.0, a_accel_max=2.0, b_min=3.0, b_max=6.0, mu_hat=1.0
) -> float:
    """RSS longitudinal safe distance (Shalev-Shwartz 2017, Lemma 2); b_min is capped at 0.7 * mu_hat * g (cautious), b_max at mu_hat * g (the lead's physical limit)."""
    b_min, b_max = min(b_min, 0.7 * mu_hat * G), min(b_max, mu_hat * G)
    vr = v_rear + t_react * a_accel_max
    return max(
        0.0,
        v_rear * t_react + 0.5 * a_accel_max * t_react**2 + vr**2 / (2 * b_min) - v_front**2 / (2 * b_max),
    )


def ttc(gap: float, closing_speed: float) -> float:
    return gap / closing_speed if closing_speed > 0 else float("inf")


def _pos(h, ts):
    """Hypothesis position at times `ts`; constant velocity of the last step beyond the 3 s horizon."""
    ts = np.asarray(ts, dtype=float)
    over = np.maximum(ts - _T31[-1], 0.0)
    return (
        np.interp(ts, _T31, h.x) + (h.x[-1] - h.x[-2]) / DT * over,
        np.interp(ts, _T31, h.y) + (h.y[-1] - h.y[-2]) / DT * over,
    )


def _required(rear_v: float, front_v: float, cfg: BehaviorConfig, mu_hat: float) -> float:
    if cfg.gap_rule == "rss":
        return rss_gap_required(rear_v, front_v, cfg.t_react, cfg.a_accel_max, cfg.b_min, cfg.b_max, mu_hat)
    v_rel = max(rear_v - front_v, 0.0)  # P2-C1: a slower follower leaves only d_min
    return cfg.d_min + v_rel * cfg.t_react + v_rel**2 / (2 * cfg.a_brake)


def gap_ok(
    ego: EgoState,
    lead: PredictedObject | None,
    follower: PredictedObject | None,
    t_cross: float,
    cfg: BehaviorConfig,
    mu_hat: float = 1.0,
) -> bool:
    """Gaps at `t_cross` on every hypothesis (prob >= prob_min), measured along the ego heading, ego at constant speed."""
    ux, uy = np.cos(ego.psi), np.sin(ego.psi)
    for obj, is_lead in ((lead, True), (follower, False)):
        for h in () if obj is None else obj.hypotheses:
            if h.prob < cfg.prob_min:
                continue
            x, y = _pos(h, [t_cross, t_cross + DT])
            sep = (x[0] - ego.x) * ux + (y[0] - ego.y) * uy - ego.vx * t_cross
            v_o = ((x[1] - x[0]) * ux + (y[1] - y[0]) * uy) / DT
            gap = (sep if is_lead else -sep) - (obj.size[0] + cfg.ego_length) / 2
            req = _required(ego.vx, v_o, cfg, mu_hat) if is_lead else _required(v_o, ego.vx, cfg, mu_hat)
            if gap < req:
                return False
    return True


def crossing_time(dist: float, a: float) -> float:
    """Time to cover `dist` from standstill at constant acceleration `a`."""
    return float(np.sqrt(2 * dist / a))


def _track(p: PredictedObject, route: Route):
    """(s, lateral, along-route speed, most likely hypothesis) of an object on `route`, from its first prediction point."""
    h = max(p.hypotheses, key=lambda h: h.prob)
    pr = route.project(h.x[0], h.y[0])
    v = ((h.x[1] - h.x[0]) * np.cos(pr.heading) + (h.y[1] - h.y[0]) * np.sin(pr.heading)) / DT
    return pr.s, pr.lateral, float(v), h


class BehaviorPlanner:
    def __init__(
        self,
        cfg: BehaviorConfig = BehaviorConfig(),
        graph: LaneGraph | None = None,
        global_planner: GlobalPlanner | None = None,
    ) -> None:
        self.cfg, self.graph, self.gp = cfg, graph, global_planner
        self._routes: dict[int, Route] = {}
        self._fns = {
            "MRM_PULLOVER": self._mrm,
            "TOR_FALLBACK": self._tor,
            "STOP_FOR_SIGNAL": self._signal,
            "YIELD": lambda c: self._zone(c, "YIELD", False),
            "UNPROTECTED_TURN": lambda c: self._zone(c, "UNPROTECTED_TURN", True),
            "CONSTRUCTION_BYPASS": self._bypass,
            "OVERTAKE": self._overtake,
            "LANE_CHANGE": self._lane_change,
        }
        self.reset()

    def reset(self) -> None:
        self._name, self._t_enter, self._last, self._d = "LANE_FOLLOW", 0.0, None, {}
        self._slow_since: float | None = None
        self._served, self._sign_t, self._go_s = False, None, None
        self.replan_needed = (
            False  # set when an optional lane change completes; the caller then calls `replan`
        )

    @property
    def state(self) -> str:
        return self._last.state if self._last else "LANE_FOLLOW"

    # --- API ---
    def step(
        self,
        world: WorldModel,
        t: float,
        *,
        supervisor: Literal["tor", "mrm"] | None = None,
        shoulder: int | None = None,
    ) -> Maneuver:
        c = self._ctx(world, t, supervisor, shoulder)
        self._track_slow_lead(c)
        for name in ORDER[:-1]:
            m = self._fns[name](c)
            if m is None and name == self._name and t - self._t_enter < self.cfg.dwell.get(name, 0.0):
                m = self._last
            if m is not None:
                break
        else:
            name, m = "LANE_FOLLOW", self._follow(c)
        if name != self._name:
            self._name, self._t_enter = name, t
        self._last = m
        return m

    def replan(self, world: WorldModel) -> LanePlan | None:
        """Re-plan from the ego pose. needs_replan never fires after a 3.5 m optional lane change, so this is explicit."""
        self.replan_needed = False
        e = world.ego
        return self.gp.plan(e.x, e.y, e.psi, world.plan.goal) if self.gp else None

    # --- context ---
    def _ctx(self, world, t, sup, shoulder):
        plan, ego, tr = world.plan, world.ego, world.traffic
        s = plan.route.project(ego.x, ego.y).s
        c = SimpleNamespace(
            w=world,
            t=t,
            s=s,
            v=ego.vx,
            lim=tr.speed_limit,
            lw=tr.lane_width,
            sup=sup,
            shoulder=shoulder,
            lead=None,
        )
        best = None
        for p in world.predictions:
            ps, lat, v, h = _track(p, plan.route)
            if ps > s and abs(lat) < c.lw / 2 and (best is None or ps < best.s):
                best = SimpleNamespace(
                    p=p,
                    s=ps,
                    v=v,
                    gap=ps - s - (p.size[0] + self.cfg.ego_length) / 2,
                    id=p.track_id,
                    xy=(h.x[0], h.y[0]),
                )
        c.lead = best
        c.idx = plan.segments.index(world.lane) if world.lane in plan.segments else None
        return c

    def _man(self, c, state, v=None, s_stop=None, leave=False, lane=None, deadline=None) -> Maneuver:
        return Maneuver(
            state, c.w.lane if lane is None else lane, c.lim if v is None else v, s_stop, leave, deadline
        )

    def _track_slow_lead(self, c) -> None:
        ld, cfg = c.lead, self.cfg
        slow = ld is not None and cfg.overtake_speed <= ld.v < cfg.slow_lead_frac * c.lim
        self._slow_since = (c.t if self._slow_since is None else self._slow_since) if slow else None

    def _seg_route(self, seg_id: int) -> Route:
        if seg_id not in self._routes:
            sg = self.graph.segments[seg_id]
            self._routes[seg_id] = RouteBuilder.from_waypoints(sg.center, sg.speed_limit, sg.width)
        return self._routes[seg_id]

    def _legal(self, c) -> list[tuple[str, int]]:
        """(direction, target segment) of the lane changes the graph allows from the ego lane, left first."""
        if self.graph is None or c.w.lane not in self.graph.graph:
            return []
        out = [
            (d["kind"].split("_")[-1][0].upper(), v)
            for _, v, d in self.graph.graph.out_edges(c.w.lane, data=True)
            if d["kind"].startswith("lane_change")
        ]
        return sorted(out)  # "L" < "R"

    def _lane_gap_ok(self, c, tgt: int) -> bool:
        r, ego = self._seg_route(tgt), c.w.ego
        e, lead, foll = r.project(ego.x, ego.y).s, None, None
        for p in c.w.predictions:
            s, lat, _, _ = _track(p, r)
            if abs(lat) < r.lane_width[0] / 2:
                if s > e and (lead is None or s < lead[0]):
                    lead = (s, p)
                if s <= e and (foll is None or s > foll[0]):
                    foll = (s, p)
        return gap_ok(ego, lead and lead[1], foll and foll[1], self.cfg.t_cross, self.cfg, c.w.mu_est)

    def _free(self, c, route: Route, lat_lo, lat_hi, s_a, s_b, ignore, t_extra=0.0) -> bool:
        """No hypothesis (prob >= prob_min) of another object overlaps lateral [lat_lo, lat_hi] x s [s_a, s_b] while the ego passes."""
        ts = np.arange(0.0, (s_b - s_a) / max(c.v, self.cfg.v_pass_min) + t_extra + 0.5, 0.5)
        for p in c.w.predictions:
            if p.track_id == ignore:
                continue
            for h in p.hypotheses:
                if h.prob < self.cfg.prob_min:
                    continue
                for x, y in zip(*_pos(h, ts), strict=True):
                    pr = route.project(x, y)
                    hw = p.size[1] / 2
                    if s_a <= pr.s <= s_b and pr.lateral + hw > lat_lo and pr.lateral - hw < lat_hi:
                        return False
        return True

    # --- entries ---
    def _follow(self, c) -> Maneuver:
        v, ld, cfg = c.lim, c.lead, self.cfg
        if ld is not None:
            v = float(
                np.clip(ld.v + cfg.follow_gain * (ld.gap - (cfg.d_min + cfg.headway * ld.v)), 0.0, c.lim)
            )
        return self._man(c, "LANE_FOLLOW", v)

    def _light_stop(self, c) -> float | None:
        tr = c.w.traffic
        d = tr.dist_to_stop_line
        red = tr.light_state == TrafficLightState.RED
        # same rule as stack.py: yellow is run when the car cannot stop at comfort deceleration
        yel = tr.light_state == TrafficLightState.YELLOW and d >= c.v**2 / (2 * self.cfg.a_comfort)
        return c.s + d if (red or yel) and np.isfinite(d) and d >= 0 else None

    def _mrm(self, c):
        if c.sup != "mrm":
            return None
        decel = min(self.cfg.mrm_decel, self.cfg.mrm_mu_frac * c.w.mu_est * G)
        lane = c.w.lane if c.shoulder is None else c.shoulder
        return self._man(c, "MRM_PULLOVER", min(c.lim, max(c.v, 0.0)), c.s + c.v**2 / (2 * decel), lane=lane)

    def _tor(self, c):
        if c.sup != "tor":
            return None
        return self._man(
            c, "TOR_FALLBACK", self.cfg.tor_scale * self._follow(c).v_target, self._light_stop(c)
        )

    def _signal(self, c):
        stops, d = [self._light_stop(c)], c.w.traffic.dist_to_stop_sign
        if not np.isfinite(d):
            self._served, self._sign_t = False, None
        elif not self._served and d >= 0:
            if d < 1.0 and c.v < 0.2:  # at the line: serve the dwell
                self._sign_t = c.t if self._sign_t is None else self._sign_t
                if c.t - self._sign_t >= self.cfg.stop_sign_dwell_s:
                    self._served, self._sign_t = True, None
            if not self._served:
                stops.append(c.s + d)
        stops = [x for x in stops if x is not None]
        return self._man(c, "STOP_FOR_SIGNAL", s_stop=min(stops)) if stops else None

    def _turn_ahead(self, c) -> bool:
        i, plan = c.idx, c.w.plan
        return i is not None and any(q == "turn_left" for q in plan.cues[i : i + 2])

    def _conflict(self, c, d, margin) -> bool:
        """A non-parallel hypothesis is in the zone [d, d + zone_len] ahead during the ego's crossing window +- margin."""
        cfg, route = self.cfg, c.w.plan.route
        z0 = c.s + d
        t_in = d / max(c.v, 2.0)
        ts = np.arange(
            max(0.0, t_in - margin),
            t_in + crossing_time(cfg.zone_len + cfg.ego_length, cfg.a_start) + margin,
            DT,
        )
        psi_z = float(route.sample(np.array([min(z0, route.length)]))["psi"][0])
        for p in c.w.predictions:
            for h in p.hypotheses:
                if h.prob < cfg.prob_min or np.cos(h.psi[0] - psi_z) > 0.87:
                    continue  # same direction: a lead, not cross traffic
                for x, y in zip(*_pos(h, ts), strict=True):
                    pr = route.project(x, y)
                    if z0 <= pr.s <= z0 + cfg.zone_len and abs(pr.lateral) < c.lw / 2 + max(p.size[:2]) / 2:
                        return True
        return False

    def _zone(self, c, name, turn):
        tr, cfg = c.w.traffic, self.cfg
        d, active = tr.dist_to_junction, self._name == name
        if self._turn_ahead(c) != turn or not (
            tr.light_state == TrafficLightState.NONE or turn and tr.light_state == TrafficLightState.GREEN
        ):
            return None
        if self._go_s is not None:
            if c.s - self._go_s < 40.0:  # went through: no second stop in this junction
                return None
            self._go_s = None
        if not (np.isfinite(d) and 0 <= d <= cfg.yield_range) or not (
            active or d + 0.5 >= c.v**2 / (2 * cfg.a_brake)
        ):
            return None  # cannot stop comfortably before the zone: no entry
        if self._conflict(c, d, cfg.turn_margin if turn else cfg.yield_margin):
            return self._man(c, name, s_stop=c.s + d)
        if active and c.t - self._t_enter >= cfg.dwell.get(name, 0.0):
            self._go_s = c.s
        return None

    def _obstacle(self, c, max_v):
        ld = c.lead
        trig = max(self.cfg.trigger_min, c.v * self.cfg.trigger_s)
        return ld if ld is not None and ld.v < max_v and ld.gap <= trig else None

    def _passed(self, c, route: Route, ob) -> bool:
        """Ego is `return_gap` clear of the obstacle `ob` (tracked by id) and of the row of static objects it belongs to
        (`self._d["row"]` holds their ids), or the obstacle is gone."""
        tracks = {p.track_id: (p, _track(p, route)) for p in c.w.predictions}
        if ob.id not in tracks:
            return True
        p0, (s0, lat0, _, _) = tracks[ob.id]
        row, end = {ob.id}, s0 + p0.size[0] / 2
        for i, (p, (s, lat, v, _)) in sorted(tracks.items(), key=lambda kv: kv[1][1][0]):
            if (
                i != ob.id
                and abs(v) < self.cfg.static_speed
                and abs(lat - lat0) < max(p0.size[1], p.size[1])
                and s - p.size[0] / 2 <= end + self.cfg.row_gap
                and s + p.size[0] / 2 > s0
            ):
                row.add(i)
                end = max(end, s + p.size[0] / 2)
        self._d["row"] = row
        return route.project(c.w.ego.x, c.w.ego.y).s > end + self.cfg.ego_length / 2 + self.cfg.return_gap

    def _bypass(self, c):
        cfg, d = self.cfg, self._d
        if self._name == "CONSTRUCTION_BYPASS":
            ob = d["ob"]
            return (
                None
                if self._passed(c, c.w.plan.route, ob)
                else self._man(c, "CONSTRUCTION_BYPASS", leave=True)
            )
        ob = self._obstacle(c, cfg.static_speed)
        if ob is None or self._legal(c):
            return None
        end = ob.s + ob.p.size[0] / 2 + cfg.return_m
        # left band (the possibly oncoming side) must be free for the passing time plus bypass_margin_s
        if not self._free(
            c, c.w.plan.route, c.lw / 2, 1.5 * c.lw + 0.5, c.s, end, ob.id, cfg.bypass_margin_s
        ):
            return None
        self._d = {"ob": ob}
        return self._man(c, "CONSTRUCTION_BYPASS", leave=True)

    def _overtake(self, c):
        cfg, d = self.cfg, self._d
        if self._name == "OVERTAKE":
            orig = self._seg_route(d["orig"])
            passed = self._passed(c, orig, d["ob"])
            ego = c.w.ego
            if passed and abs(orig.project(ego.x, ego.y).lateral) < cfg.done_lat:
                return None
            return self._man(c, "OVERTAKE", lane=d["orig"] if passed else d["tgt"])
        ob = self._obstacle(c, cfg.overtake_speed)
        if ob is None:
            return None
        for _, tgt in self._legal(c):
            r = self._seg_route(tgt)
            e, o = r.project(c.w.ego.x, c.w.ego.y).s, r.project(*ob.xy).s
            if self._free(
                c, r, -r.lane_width[0] / 2, r.lane_width[0] / 2, e, o + ob.p.size[0] / 2 + cfg.return_m, ob.id
            ) and self._lane_gap_ok(c, tgt):
                self._d = {"orig": c.w.lane, "tgt": tgt, "ob": ob}
                return self._man(c, "OVERTAKE", lane=tgt)
        return None

    def _lane_change(self, c):
        cfg, d, ego = self.cfg, self._d, c.w.ego
        if self._name.startswith("LANE_CHANGE"):
            pt, ps = self._seg_route(d["tgt"]), self._seg_route(d["src"])
            d["crossed"] |= abs(ps.project(ego.x, ego.y).lateral) > ps.lane_width[0] / 2
            if abs(pt.project(ego.x, ego.y).lateral) < cfg.done_lat:
                d["done"] = c.t if d["done"] is None else d["done"]
                if c.t - d["done"] >= cfg.done_s:
                    self.replan_needed = d["reason"] == "speed"
                    self._slow_since = None
                    return None
            else:
                d["done"] = None
            if not d["crossed"] and not self._lane_gap_ok(c, d["tgt"]):
                return None  # abort before crossing the line
            return self._man(c, d["state"], lane=d["tgt"], deadline=d["deadline"])
        if self.graph is None:
            return None
        plan, tgt, reason, deadline = c.w.plan, None, None, None
        if (
            c.idx is not None
            and c.idx + 1 < len(plan.segments)
            and (plan.cues[c.idx].startswith("lane_change") or plan.cues[c.idx] == "merge")
        ):
            t_seg = plan.segments[
                c.idx + 1
            ]  # P1-C1: windows list every acceptable lane, so pick the one for the planned change
            win = next((w for w in plan.windows if w[2] == t_seg and w[0] <= c.s <= w[1]), None)
            pt = self._seg_route(t_seg)
            if (
                win is not None and abs(pt.project(ego.x, ego.y).lateral) >= cfg.done_lat
            ):  # not already in the new lane
                tgt, reason, deadline = t_seg, "merge" if plan.cues[c.idx] == "merge" else "route", win[1]
        elif (
            not self.replan_needed
            and self._slow_since is not None
            and c.t - self._slow_since >= cfg.slow_lead_s
        ):  # stale plan until replan
            tgt, reason = next((t for _, t in self._legal(c) if self._lane_gap_ok(c, t)), None), "speed"
        if tgt is None or (
            reason != "speed" and not self._lane_gap_ok(c, tgt)
        ):  # speed: checked in the search
            return None
        kind = self.graph.graph[c.w.lane][tgt]["kind"]
        state = "LANE_CHANGE_" + kind.split("_")[-1][0].upper()
        self._d = {
            "tgt": tgt,
            "src": c.w.lane,
            "reason": reason,
            "deadline": deadline,
            "state": state,
            "crossed": False,
            "done": None,
        }
        return self._man(c, state, lane=tgt, deadline=deadline)
