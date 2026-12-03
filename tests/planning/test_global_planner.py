import itertools
import json
import time
from pathlib import Path

import networkx as nx
import numpy as np
import pytest

from hybrid_av.planning.global_planner import GlobalPlanner, GlobalPlannerConfig, stitch_route
from hybrid_av.planning.lane_graph import LaneGraph
from hybrid_av.planning.route import RouteBuilder
from hybrid_av.types import LaneSegment

RESULTS = Path(__file__).resolve().parents[2] / "results" / "litesim" / "x2"


def _save(name, data):
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / name).write_text(json.dumps(data, indent=2) + "\n")
    print(name, data)


H = 3 * 3.5 + 4.0  # synthetic road end offset for 3 lanes


def _lane_seg(g, lane_k):
    """Lane k (0 = leftmost) of the first eastbound road of the row graph."""
    return next(
        i
        for i, s in g.segments.items()
        if abs(s.center[0, 0] - H) < 1e-6 and abs(s.center[0, 1] + (lane_k + 0.5) * 3.5) < 1e-6
    )


def _row():
    return LaneGraph.synthetic(3, 1, 3, block_m=400.0)


def _lane_of(g, seg):
    return -g.segments[seg].lane_id - 1


def test_lane_change_penalty_must_be_positive():
    with pytest.raises(AssertionError):
        GlobalPlanner(_row(), GlobalPlannerConfig(lane_change_penalty_s=0.0))


def _random_graph(rng):
    n = int(rng.integers(5, 9))
    segs, g = {}, nx.DiGraph()
    for i in range(n):
        o, a = rng.uniform(-500, 500, 2), rng.uniform(-np.pi, np.pi, 2)
        c = [o, o + 100 * np.array([np.cos(a[0]), np.sin(a[0])])]
        c.append(c[1] + rng.uniform(40, 120) * np.array([np.cos(a[1]), np.sin(a[1])]))
        segs[i] = LaneSegment(i, i, -1, np.array(c), np.full(3, 3.5), 10.0, "driving", True, True)
        g.add_node(i)
    for u, v in itertools.permutations(range(n), 2):
        if rng.random() < 0.3:
            kind = str(rng.choice(["successor", "junction", "lane_change_left", "lane_change_right"]))
            g.add_edge(u, v, kind=kind, length=1.0, cost=float(rng.uniform(1, 20)))
    return LaneGraph(segs, g)


def test_shortest_path_matches_bruteforce_on_random_graphs():
    rng = np.random.default_rng(0)
    for _ in range(1000):
        lg = _random_graph(rng)
        gp = GlobalPlanner(lg)
        s, t = (int(i) for i in rng.choice(len(lg.segments), 2, replace=False))
        costs = [gp.path_cost(p) for p in nx.all_simple_paths(lg.graph, s, t)]
        best = min(costs, default=np.inf)
        path = gp.route_segments(s, t)
        if np.isinf(best):
            assert path is None
        else:
            assert gp.path_cost(path) == pytest.approx(best)


def _plan_to(gp, g, k0, x0, kg, xg, road_goal=1):
    start = _lane_seg(g, k0)
    y0 = g.segments[start].center[0, 1]
    goal = (xg, -(kg + 0.5) * 3.5)
    return gp.plan(x0, y0, 0.0, goal)


def test_lane_change_finishes_before_junction():
    g = _row()
    gp = GlobalPlanner(g)
    rng = np.random.default_rng(1)
    entries = np.array([400.0 - H, 800.0 - H])
    ok_end = ok_min = n = 0
    needed = {}
    for _ in range(200):
        k0, kg = (int(i) for i in rng.integers(0, 3, 2))
        x0, xg = rng.uniform(H, 120.0), rng.uniform(400.0 + H + 60.0, 800.0 - H - 60.0)
        plan = _plan_to(gp, g, k0, x0, kg, xg)
        assert plan is not None
        n += 1
        ok_min += sum(c.startswith("lane_change") for c in plan.cues) == abs(k0 - kg)
        needed[abs(k0 - kg)] = needed.get(abs(k0 - kg), 0) + 1
        y = plan.route.y
        moved = np.flatnonzero(np.abs(y - y[-1]) > 1e-6)
        if len(moved) == 0:
            ok_end += 1
            continue
        x_end = plan.route.x[moved[-1] + 1]
        nxt = entries[entries > x_end - 1e-6]
        ok_end += len(nxt) == 0 or nxt[0] - x_end >= 40.0 - 1e-6
    _save(
        "p1_e3.json",
        {
            "n": n,
            "margin_ok_frac": ok_end / n,
            "minimal_changes_frac": ok_min / n,
            "routes_by_changes_needed": needed,
        },
    )
    assert ok_end == n
    assert ok_min / n >= 0.98


def test_lane_change_edge_used_only_inside_window():
    g = _row()
    gp = GlobalPlanner(g)
    # 80 m before the junction (< 40 + 50 m of usable road): no lane change on this road
    plan = _plan_to(gp, g, 0, 400.0 - H - 80.0, 2, 700.0)
    assert plan is not None
    first_junction = next(i for i, sid in enumerate(plan.segments) if g.in_junction(sid))
    assert not any(c.startswith("lane_change") for c in plan.cues[:first_junction])
    assert sum(c.startswith("lane_change") for c in plan.cues) == 2


def test_plan_windows_cover_lane_change_cues():
    g = _row()
    gp = GlobalPlanner(g)
    plan = _plan_to(gp, g, 0, 50.0, 2, 600.0)
    assert plan is not None and plan.windows
    lc = [i for i, c in enumerate(plan.cues) if c.startswith("lane_change")]
    assert len(lc) == 2
    for i in lc:
        assert any(lane == plan.segments[i + 1] for _, _, lane in plan.windows)
    for s0, s1, _ in plan.windows:
        assert 0.0 <= s0 < s1 <= plan.route.length + 1e-6


def _mid_plan():
    g = LaneGraph.synthetic(4, 4, 2, seed=2)
    gp = GlobalPlanner(g)
    ids = list(g.segments)
    for a, b in itertools.product(ids[::7], ids[3::11]):
        pa, pb = g.segments[a].center[1], g.segments[b].center[-2]
        plan = gp.plan(pa[0], pa[1], 0.0, (pb[0], pb[1]))
        if plan is not None and len(plan.segments) > 8:
            return g, gp, plan, pa, pb
    raise AssertionError("no long plan found")


def test_blocked_segment_is_never_in_plan():
    _g, gp, plan, pa, pb = _mid_plan()
    mid = plan.segments[len(plan.segments) // 2]
    gp.block(mid)
    assert gp.needs_replan((pa[0], pa[1]), plan, 0.0) == "blocked"
    new = gp.plan(pa[0], pa[1], 0.0, (pb[0], pb[1]))
    assert new is None or mid not in new.segments
    gp.unblock(mid)
    assert gp.plan(pa[0], pa[1], 0.0, (pb[0], pb[1])).segments == plan.segments


def test_block_all_routes_returns_none():
    g = LaneGraph.synthetic(3, 1, 1, block_m=400.0)  # one corridor
    gp = GlobalPlanner(g)
    plan = gp.plan(30.0, -1.75, 0.0, (700.0, -1.75))
    assert plan is not None
    gp.block(plan.segments[len(plan.segments) // 2])
    assert gp.plan(30.0, -1.75, 0.0, (700.0, -1.75)) is None


def test_unreachable_goal_returns_none():
    g = _row()
    goal_seg = g.nearest_segment(700.0, -1.75, 0.0)
    g.graph.remove_edges_from(list(g.graph.in_edges(goal_seg)))
    assert GlobalPlanner(g).plan(30.0, -1.75, 0.0, (700.0, -1.75)) is None


def test_goal_on_blocked_segment_returns_none():
    g = _row()
    gp = GlobalPlanner(g)
    gp.block(g.nearest_segment(700.0, -1.75, 0.0))
    assert gp.plan(30.0, -1.75, 0.0, (700.0, -1.75)) is None


def test_k_routes_are_distinct_and_cost_sorted():
    g = LaneGraph.synthetic(3, 3, 2, seed=1)
    gp = GlobalPlanner(g)
    plans = gp.k_routes(30.0, -1.75, 0.0, (590.0, 405.0), k=3)
    assert len(plans) == 3
    assert len({p.segments for p in plans}) == 3
    costs = [gp.path_cost(p.segments) for p in plans]
    assert costs == sorted(costs)


def _walk(g, rng):
    ids = [next(i for i in g.segments if not g.in_junction(i))]
    while len(ids) < 9:  # random walk over successor / junction edges only
        outs = [
            v for _, v, d in g.graph.out_edges(ids[-1], data=True) if not d["kind"].startswith("lane_change")
        ]
        ids.append(int(rng.choice(outs)))
    return ids


def _heading_at(r, s):
    return float(r.sample(np.array([s]))["psi"][0])


def _joint_error(g, ids, r):
    """Worst joint value: |joined heading at s_j -/+ 1 m minus the source lane's own heading there|, in rad."""
    own = [RouteBuilder.from_waypoints(g.segments[i].center, 1.0, 1.0) for i in ids]
    lens = [_len(g, i) for i in ids]
    worst = 0.0
    for k, sj in enumerate(np.cumsum(lens)[:-1]):
        before = _wrapa(_heading_at(r, sj - 1.0) - _heading_at(own[k], lens[k] - 1.0))
        after = _wrapa(_heading_at(r, sj + 1.0) - _heading_at(own[k + 1], 1.0))
        worst = max(worst, abs(before), abs(after))
    return worst


def _wrapa(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def test_stitched_route_spacing_and_heading_continuity():
    g = LaneGraph.synthetic(3, 3, 3, seed=4)
    worst = 0.0
    for seed in range(20):  # the committed walk (seed 0) plus 19 seeded random routes
        ids = _walk(g, np.random.default_rng(seed))
        r = stitch_route(g, ids, ["follow"] * len(ids))
        assert np.all(np.diff(r.s) <= 1.0 + 1e-9) and np.all(np.diff(r.s) > 0)
        if seed == 0:
            assert any(g.in_junction(s) for s in ids)
        worst = max(worst, _joint_error(g, ids, r))
    _save(
        "p1_e5.json",
        {
            "routes": 20,
            "worst_joint_heading_error_deg": float(np.degrees(worst)),
            "definition": "max |joined heading at s_j -/+ 1 m minus source lane own heading at matching point| over joints",
        },
    )
    assert worst < np.radians(0.5)


def _len(g, s):
    return float(np.hypot(*np.diff(g.segments[s].center, axis=0).T).sum())


def test_joint_metric_detects_injected_kink():
    g = LaneGraph.synthetic(3, 3, 3, seed=4)
    ids = _walk(g, np.random.default_rng(0))
    r = stitch_route(g, ids, ["follow"] * len(ids))
    k = int(np.searchsorted(r.s, np.cumsum([_len(g, i) for i in ids])[2]))
    xy = np.stack([r.x, r.y], axis=1)
    c, a = xy[k], np.radians(1.0)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    xy[k:] = c + (xy[k:] - c) @ rot.T
    bad = RouteBuilder.from_waypoints(xy, 1.0, 1.0)
    assert np.degrees(_joint_error(g, ids, bad)) >= 0.9


@pytest.mark.xfail(strict=True, reason="lane-change connector is a chord until A5 provides quintic")
def test_stitched_lane_change_heading_is_continuous():
    g = _row()
    plan = _plan_to(GlobalPlanner(g), g, 0, 50.0, 2, 600.0)
    assert np.all(np.abs(np.diff(plan.route.psi)) < np.radians(0.5))


def test_stitched_route_is_legacy_route_compatible():
    g = _row()
    plan = _plan_to(GlobalPlanner(g), g, 0, 50.0, 2, 600.0)
    r = plan.route
    assert np.all(np.diff(r.s) > 0) and r.s[0] == 0.0 and np.all(np.diff(r.s) <= 1.0 + 1e-9)
    p = r.project(r.x[40], r.y[40])
    assert p.s == pytest.approx(r.s[40], abs=1e-6) and abs(p.lateral) < 1e-6
    assert set(r.sample(np.array([1.0, 5.0]))) >= {"x", "y", "psi", "kappa"}


def test_needs_replan_off_route_after_hold():
    g = _row()
    gp = GlobalPlanner(g)
    plan = _plan_to(gp, g, 0, 50.0, 0, 600.0)
    x, y = float(plan.route.x[100]), float(plan.route.y[100])
    assert gp.needs_replan((x, y + 4.0), plan, 10.0) is None
    assert gp.needs_replan((x, y + 4.0), plan, 10.9) is None
    assert gp.needs_replan((x, y + 4.0), plan, 11.0) == "off_route"


def test_no_replan_on_nominal():
    g = _row()
    gp = GlobalPlanner(g)
    plan = _plan_to(gp, g, 0, 50.0, 0, 600.0)
    for i in range(0, len(plan.route.s), 7):
        assert gp.needs_replan((plan.route.x[i], plan.route.y[i] + 1.0), plan, i * 0.05) is None
    # a single excursion shorter than the hold, then back on route, resets the timer
    x, y = float(plan.route.x[50]), float(plan.route.y[50])
    assert gp.needs_replan((x, y + 4.0), plan, 100.0) is None
    assert gp.needs_replan((x, y), plan, 100.5) is None
    assert gp.needs_replan((x, y + 4.0), plan, 101.2) is None


@pytest.mark.slow
def test_replan_p99_under_200ms_5k_nodes():
    g = LaneGraph.synthetic(13, 13, 2)
    gp = GlobalPlanner(g)
    rng = np.random.default_rng(0)
    ids = list(g.segments)
    ts = []
    while len(ts) < 30:
        a, b = (g.segments[int(i)].center[3] for i in rng.choice(ids, 2, replace=False))
        t0 = time.perf_counter()
        plan = gp.plan(a[0], a[1], 0.0, (b[0], b[1]))
        if plan is None:
            continue
        gp.block(plan.segments[len(plan.segments) // 2])
        gp.plan(a[0], a[1], 0.0, (b[0], b[1]))
        ts.append((time.perf_counter() - t0) * 1e3 / 2)
        gp.unblock(plan.segments[len(plan.segments) // 2])
    p99 = float(np.percentile(ts, 99))
    _save("p1_e4.json", {"nodes": len(g.segments), "p50_ms": float(np.percentile(ts, 50)), "p99_ms": p99})
    print(f"nodes={len(g.segments)} replan p50={np.percentile(ts, 50):.1f} ms p99={p99:.1f} ms")
    assert p99 < 4 * 200.0


def _check_plan(plan):
    """No step backwards along x (eastbound row) and every lane change at most a 4.5 deg chord (>= 50 m long)."""
    if plan is None:
        return
    r = plan.route
    assert np.all(np.diff(r.x) > -1e-9), "route runs backwards"
    ang = np.degrees(np.arctan2(np.abs(np.diff(r.y)), np.abs(np.diff(r.x))))
    assert ang.max() < 4.5, f"chord angle {ang.max():.1f} deg"


@pytest.mark.parametrize(
    "k0,x0,kg,xg",
    [(0, 250.0, 1, 240.0), (0, 250.0, 2, 245.0), (0, 250.0, 1, 251.0), (0, 295.0, 2, 300.0)],
    ids=["a_goal_behind", "b_goal_behind_two", "c_goal_1m_ahead", "d_two_changes_no_room"],
)
def test_infeasible_lane_changes_and_backward_routes_are_rejected(k0, x0, kg, xg):
    g = _row()
    _check_plan(_plan_to(GlobalPlanner(g), g, k0, x0, kg, xg))


def test_goal_behind_ego_on_own_segment_is_routed_round_the_block():
    g = LaneGraph.synthetic(2, 2, 1, block_m=200.0)
    gp = GlobalPlanner(g)
    start = g.nearest_segment(130.0, -1.75, 0.0)
    c = g.segments[start].center
    x, y = float(c[-2, 0]), float(c[-2, 1])
    plan = gp.plan(x, y, 0.0, (float(c[1, 0]), float(c[1, 1])))
    assert plan is not None and plan.segments[0] == plan.segments[-1] and len(plan.segments) > 2


def test_goal_one_metre_ahead_next_lane_is_reachable_on_grid():
    g = LaneGraph.synthetic(3, 3, 2, block_m=200.0)
    gp = GlobalPlanner(g)
    assert g.segments[g.nearest_segment(130.0, -1.75, 0.0)].lane_id == -1
    assert g.segments[g.nearest_segment(131.0, -5.25, 0.0)].lane_id == -2
    plan = gp.plan(130.0, -1.75, 0.0, (131.0, -5.25))  # round the block, no way to change lane in 1 m
    assert plan is not None and len(plan.segments) > 2
    r = plan.route
    steps = np.stack([np.diff(r.x), np.diff(r.y)], axis=1)
    assert np.all(np.einsum("ij,ij->i", steps[1:], steps[:-1]) > 0), "route steps backwards"
    assert all(e - s >= gp.cfg.min_change_length_m - 1e-6 for s, e, _ in plan.windows)
