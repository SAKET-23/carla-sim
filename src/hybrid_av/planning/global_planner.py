"""Tier 1: lane-level route search, lane-change windows, re-plan triggers, route stitching (planning-1 task 3)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import islice, pairwise

import networkx as nx
import numpy as np

from hybrid_av.planning.frenet import quintic
from hybrid_av.planning.lane_graph import LaneGraph
from hybrid_av.planning.route import Route, RouteBuilder
from hybrid_av.types import LanePlan

_MAX_CANDIDATES = 20  # shortest_simple_paths candidates examined for a feasible plan
_TURN_RAD = 0.35  # a connector whose heading changes more than this is a turn
_CONNECTOR_STEP = 0.5  # m, spacing of the points of a lane-change connector


@dataclass(frozen=True, slots=True)
class GlobalPlannerConfig:
    lane_change_penalty_s: float = 5.0
    turn_penalty_s: float = 3.0
    min_change_length_m: float = 50.0  # a lane change occupies at least this much road
    finish_before_junction_m: float = 40.0
    replan_lateral_m: float = 3.5
    replan_hold_s: float = 1.0


def _arc(c: np.ndarray) -> np.ndarray:
    return np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(c, axis=0).T))])


def _wrap(a: float) -> float:
    return float((a + np.pi) % (2 * np.pi) - np.pi)


def _junction_out(graph: LaneGraph, seg_id: int) -> bool:
    return any(d["kind"] == "junction" for _, _, d in graph.graph.out_edges(seg_id, data=True))


def _stitch(graph, ids, cues, cfg, s_a=0.0, s_b=None):
    """Centre line through `ids` from arc `s_a` on the first to `s_b` on the last segment.

    Returns (Route, spans, conns, ok): route-s span of each segment's piece, (index, s0, s1) per lane change, and
    whether the plan is feasible (every change is a full cfg.min_change_length_m long and the route never runs backwards).
    A run of n changes on one road is laid back to back from the run's entry station, each cfg.min_change_length_m
    long; a run that does not fit before the junction margin (or the goal) makes the plan infeasible.
    """
    segs = [graph.segments[i] for i in ids]
    arcs = [_arc(s.center) for s in segs]
    n = len(ids)
    xy, lim, wid, spans, conns, acc, ok = [], [], [], [None] * n, [], [0.0], True

    def at(i, s):
        c = segs[i].center
        return np.array([np.interp(s, arcs[i], c[:, 0]), np.interp(s, arcs[i], c[:, 1])])

    def left(
        i, s
    ):  # unit left normal of lane i's centre line (np.interp clamps past its end, so the normal is that of the end tangent; the offset is moot there)
        t = at(i, s + 0.5) - at(i, s - 0.5)
        return np.array([-t[1], t[0]]) / max(np.hypot(*t), 1e-9)

    def add(p, i):
        if xy and np.hypot(*(p - xy[-1])) < 1e-6:
            return
        if xy:
            acc[0] += float(np.hypot(*(p - xy[-1])))
        xy.append(p)
        lim.append(segs[i].speed_limit)
        wid.append(float(segs[i].width.mean()))

    i, a = 0, s_a
    while i < n:
        j = i
        while j < n - 1 and cues[j].startswith("lane_change"):
            j += 1
        b = s_b if (j == n - 1 and s_b is not None) else arcs[j][-1]
        if j > i:
            limit = (
                b
                if j == n - 1
                else arcs[j][-1] - (cfg.finish_before_junction_m if _junction_out(graph, ids[j]) else 0.0)
            )
            length = cfg.min_change_length_m
            ok &= a + (j - i) * length <= limit + 1e-6
            for u in range(i, j):
                add(at(u, a), u)
                s0 = acc[0]
                # quintic lateral offset (zero slope and curvature at both ends) from the source lane's centre line
                n_end = left(u, a + length)
                c = quintic(
                    0.0,
                    0.0,
                    0.0,
                    float((at(u + 1, a + length) - at(u, a + length)) @ n_end),
                    0.0,
                    0.0,
                    length,
                )
                for sg in np.linspace(0.0, length, int(np.ceil(length / _CONNECTOR_STEP)) + 1)[1:]:
                    add(at(u, a + sg) + np.polynomial.polynomial.polyval(sg, c) * left(u, a + sg), u)
                a += length
                add(at(u + 1, a), u + 1)
                spans[u] = (s0, acc[0])
                conns.append((u, s0, acc[0]))
        add(at(j, a), j)
        rs = acc[0]
        c, ar = segs[j].center, arcs[j]
        for k in np.flatnonzero((ar > a) & (ar < b)):
            add(c[k], j)
        ok &= b >= a - 1e-6
        add(at(j, b), j)
        spans[j] = (rs, acc[0])
        i, a = j + 1, 0.0
    xy = np.array(xy)
    return RouteBuilder.from_waypoints(xy, np.array(lim), np.array(wid)), spans, conns, ok


def stitch_route(graph: LaneGraph, seg_ids: Sequence[int], cues: Sequence[str]) -> Route:
    return _stitch(graph, list(seg_ids), list(cues), GlobalPlannerConfig())[0]


class GlobalPlanner:
    def __init__(self, graph: LaneGraph, cfg: GlobalPlannerConfig = GlobalPlannerConfig()) -> None:
        assert cfg.lane_change_penalty_s > 0, (
            "lane_change_penalty_s must be > 0 (lane-change edges cost 0 in the graph)"
        )
        self.graph, self.cfg = graph, cfg
        self._blocked: set[int] = set()
        self._off_since: float | None = None
        self._cache: dict = {}

    # --- cost model ---
    def _memo(self, key, fn):
        return self._cache[key] if key in self._cache else self._cache.setdefault(key, fn())

    def _length(self, u: int) -> float:
        return self._memo(("len", u), lambda: float(_arc(self.graph.segments[u].center)[-1]))

    def _usable(self, u: int) -> float:
        """Road of `u` on which a lane change may take place (the margin before a junction is excluded)."""
        return self._length(u) - (self.cfg.finish_before_junction_m if _junction_out(self.graph, u) else 0.0)

    def _turn(self, v: int) -> float:
        def f():
            c = self.graph.segments[v].center
            return _wrap(np.arctan2(*(c[-1] - c[-2])[::-1]) - np.arctan2(*(c[1] - c[0])[::-1]))

        return self._memo(("turn", v), f)

    def _weight(self, ego: tuple[int, float] | None = None):
        cfg, blocked = self.cfg, self._blocked

        def w(u, v, d):
            if v in blocked:
                return None
            k, c = d["kind"], d["cost"]
            if k == "junction":
                return c + (cfg.turn_penalty_s if abs(self._turn(v)) > _TURN_RAD else 0.0)
            if k.startswith("lane_change"):
                if self._usable(u) - (ego[1] if ego and ego[0] == u else 0.0) < cfg.min_change_length_m:
                    return None  # window rule: not enough road left to change lanes
                return c + cfg.lane_change_penalty_s
            return c

        return w

    def path_cost(self, seg_ids: Sequence[int]) -> float:
        w, G = self._weight(), self.graph.graph
        costs = [w(u, v, G[u][v]) for u, v in pairwise(seg_ids)]
        return float("inf") if any(c is None for c in costs) else float(sum(costs))

    def route_segments(self, start: int, goal: int, ego: tuple[int, float] | None = None) -> list[int] | None:
        if goal in self._blocked:
            return None
        try:
            return nx.dijkstra_path(self.graph.graph, start, goal, weight=self._weight(ego))
        except nx.NetworkXNoPath:
            return None

    # --- planning ---
    def block(self, seg_id: int) -> None:
        self._blocked.add(seg_id)

    def unblock(self, seg_id: int) -> None:
        self._blocked.discard(seg_id)

    def plan(self, x, y, psi, goal) -> LanePlan | None:
        return next(iter(self._plans(x, y, psi, goal, 1)), None)

    def k_routes(self, x, y, psi, goal, k: int = 3) -> list[LanePlan]:
        return self._plans(x, y, psi, goal, k)

    def _s_on(self, seg_id: int, x: float, y: float) -> float:
        c = self.graph.segments[seg_id].center
        return RouteBuilder.from_waypoints(c, 1.0, 1.0).project(x, y).s

    def _plans(self, x, y, psi, goal, k) -> list[LanePlan]:
        g = self.graph
        start, gs = g.nearest_segment(x, y, psi), g.nearest_segment(*goal)
        if gs in self._blocked:
            return []
        ego, s_goal = (start, self._s_on(start, x, y)), self._s_on(gs, *goal)
        if start == gs and s_goal > ego[1] + 1.0:
            cands = iter([[start]])
        elif (
            start == gs
        ):  # goal behind the ego: in front of the best route from a successor round to the goal
            G, loops = g.graph, []
            for _, v, d in G.out_edges(start, data=True):
                if not d["kind"].startswith("lane_change"):
                    try:
                        loops.append([start, *nx.dijkstra_path(G, v, gs, weight=self._weight())])
                    except nx.NetworkXNoPath:
                        pass
            cands = iter(sorted(loops, key=self.path_cost))
        else:
            cands = nx.shortest_simple_paths(g.graph, start, gs, weight=self._weight(ego))
        out = []
        try:
            for p in islice(cands, _MAX_CANDIDATES):  # the first k feasible of the best candidates
                plan = self._lane_plan(p, ego[1], s_goal, goal)
                if plan is not None:
                    out.append(plan)
                if len(out) == k:
                    break
        except nx.NetworkXNoPath:
            pass
        return out

    def _cues(self, path: list[int]) -> list[str]:
        G, out = self.graph.graph, []
        for i, u in enumerate(path):
            kind = G[u][path[i + 1]]["kind"] if i + 1 < len(path) else ""
            if kind.startswith("lane_change"):
                out.append(kind)
            elif self.graph.in_junction(u) and abs(self._turn(u)) > _TURN_RAD:
                out.append("turn_left" if self._turn(u) > 0 else "turn_right")
            else:
                out.append("follow")
        return out

    def _lane_plan(self, path, s_a, s_b, goal) -> LanePlan | None:
        cues = self._cues(path)
        route, spans, conns, ok = _stitch(self.graph, path, cues, self.cfg, s_a, s_b)
        if not ok or len(route.s) < 2 or route.length < 1e-3:
            return None
        return LanePlan(
            tuple(path),
            route,
            tuple(cues),
            (float(goal[0]), float(goal[1])),
            self._windows(path, cues, spans, conns),
        )

    def _windows(self, path, cues, spans, conns):
        G, cfg = self.graph.graph, self.cfg
        w0 = self._weight()
        dist = nx.single_source_dijkstra_path_length(
            G.reverse(copy=False), path[-1], weight=lambda a, b, d: w0(b, a, d)
        )
        out = [(s0, s1, path[u + 1]) for u, s0, s1 in conns]
        for i, u in enumerate(path):
            if cues[i].startswith("lane_change"):
                continue
            rs, re = spans[i]
            if _junction_out(self.graph, u) and i + 1 < len(path):
                re -= cfg.finish_before_junction_m
            if re - rs < cfg.min_change_length_m:
                continue
            out += [
                (rs, re, v)
                for _, v, d in G.out_edges(u, data=True)
                if d["kind"].startswith("lane_change") and dist.get(v, np.inf) <= dist.get(u, np.inf)
            ]
        return tuple(sorted(out))

    def needs_replan(self, ego_xy: tuple[float, float], plan: LanePlan, t: float) -> str | None:
        if self._blocked.intersection(plan.segments):
            return "blocked"
        if abs(plan.route.project(*ego_xy).lateral) <= self.cfg.replan_lateral_m:
            self._off_since = None
            return None
        if self._off_since is None:
            self._off_since = t
        return "off_route" if t - self._off_since >= self.cfg.replan_hold_s else None
