import numpy as np

from hybrid_av.planning.lane_graph import LaneGraph


def _kinds(g, u):
    return {(v, d["kind"]) for _, v, d in g.graph.out_edges(u, data=True)}


def test_json_roundtrip_is_exact(tmp_path):
    g = LaneGraph.synthetic(2, 2, 2, seed=3)
    g.to_json(str(tmp_path / "g.json"))
    h = LaneGraph.from_json(str(tmp_path / "g.json"))
    assert g.segments.keys() == h.segments.keys()
    for i, s in g.segments.items():
        t = h.segments[i]
        assert np.array_equal(s.center, t.center) and np.array_equal(s.width, t.width)
        assert (s.road_id, s.lane_id, s.speed_limit, s.lane_type) == (
            t.road_id,
            t.lane_id,
            t.speed_limit,
            t.lane_type,
        )
        assert (s.change_left, s.change_right) == (t.change_left, t.change_right)
    assert sorted(g.graph.edges(data=True), key=lambda e: e[:2]) == sorted(
        h.graph.edges(data=True), key=lambda e: e[:2]
    )


def test_synthetic_grid_edge_kinds():
    g = LaneGraph.synthetic(2, 1, 3)  # one link, two directed roads of 3 lanes
    by_road = {}
    for s in g.segments.values():
        by_road.setdefault(s.road_id, {})[s.lane_id] = s
    road = next(r for r in by_road.values() if len(r) == 3)
    lanes = sorted(road.values(), key=lambda s: -s.lane_id)  # leftmost first
    left, mid, right = lanes
    assert not left.change_left and left.change_right and mid.change_left and mid.change_right
    assert right.change_left and not right.change_right
    assert (mid.id, "lane_change_left") in _kinds(g, right.id)
    assert (right.id, "lane_change_right") in _kinds(g, mid.id)
    assert (left.id, "lane_change_left") not in _kinds(g, left.id)
    assert not any(k == "lane_change_left" for _, k in _kinds(g, left.id))
    assert not any(k == "lane_change_right" for _, k in _kinds(g, right.id))
    # 3x1 grid: the middle intersection continues every lane through a connector (junction then successor edge)
    g3 = LaneGraph.synthetic(3, 1, 3)
    for lane_id in (-1, -2, -3):
        assert any(
            d["kind"] == "successor" and g3.segments[u].lane_id == g3.segments[v].lane_id == lane_id
            for u, v, d in g3.graph.edges(data=True)
        )


def test_nearest_segment_uses_heading():
    g = LaneGraph.synthetic(2, 1, 1, block_m=200.0)
    fwd = next(
        s for s in g.segments.values() if s.center[-1, 0] > s.center[0, 0] and s.lane_type == "driving"
    )
    bwd = next(
        s for s in g.segments.values() if s.center[-1, 0] < s.center[0, 0] and s.lane_type == "driving"
    )
    x, y = 100.0, 0.0  # on the road axis, equidistant from both directions
    assert g.nearest_segment(x, y, 0.0) == fwd.id
    assert g.nearest_segment(x, y, np.pi) == bwd.id
    assert g.nearest_segment(x, y, -np.pi + 0.01) == bwd.id  # wraps


def test_start_inside_junction_snaps_by_heading():
    g = LaneGraph.synthetic(3, 3, 1)
    # centre of the middle intersection (200, 200): connectors cross there
    sid = g.nearest_segment(200.0, 200.0, np.pi / 2)
    assert g.in_junction(sid)
    c = g.segments[sid].center
    i = int(np.argmin(np.hypot(c[:, 0] - 200.0, c[:, 1] - 200.0)))
    j = min(i + 1, len(c) - 1)
    k = max(i - 1, 0)
    hd = np.arctan2(c[j, 1] - c[k, 1], c[j, 0] - c[k, 0])
    assert abs((hd - np.pi / 2 + np.pi) % (2 * np.pi) - np.pi) < np.pi / 2 + 1e-9
    other = g.nearest_segment(200.0, 200.0, -np.pi / 2)
    assert other != sid


def test_segment_spacing_at_most_2m():
    g = LaneGraph.synthetic(3, 2, 2)
    for s in g.segments.values():
        assert np.all(np.hypot(*np.diff(s.center, axis=0).T) <= 2.0 + 1e-9)
        assert s.width.shape == (len(s.center),)


def test_in_junction_true_only_on_junction_edges():
    g = LaneGraph.synthetic(3, 3, 2)
    for u in g.segments:
        incoming = {d["kind"] for _, _, d in g.graph.in_edges(u, data=True)}
        assert g.in_junction(u) == ("junction" in incoming)
    assert any(g.in_junction(u) for u in g.segments) and not all(g.in_junction(u) for u in g.segments)


def test_edge_cost_is_length_over_speed():
    g = LaneGraph.synthetic(3, 1, 2)
    u, v, d = next(e for e in g.graph.edges(data=True) if e[2]["kind"] in ("successor", "junction"))
    seg = g.segments[u]
    assert g.edge_cost(u, v) == d["cost"] == d["length"] / seg.speed_limit > 0
    lc = [d for _, _, d in g.graph.edges(data=True) if d["kind"].startswith("lane_change")]
    assert lc and all(d["cost"] == 0.0 and d["length"] == 0.0 for d in lc)  # the penalty belongs to A4


def test_synthetic_is_deterministic_per_seed():
    a, b, c = (LaneGraph.synthetic(2, 2, 2, seed=s) for s in (1, 1, 2))
    assert all(np.array_equal(a.segments[i].center, b.segments[i].center) for i in a.segments)
    assert [s.speed_limit for s in a.segments.values()] == [s.speed_limit for s in b.segments.values()]
    assert [s.speed_limit for s in a.segments.values()] != [s.speed_limit for s in c.segments.values()]
