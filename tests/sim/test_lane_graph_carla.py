import subprocess
import sys

import pytest

from hybrid_av.sim.carla_backend.lane_graph import lane_graph_from_carla
from tests.sim.fake_carla_map import FakeMap


@pytest.fixture(scope="module")
def built():
    g = lane_graph_from_carla(FakeMap())
    return g, {(s.road_id, s.lane_id): s.id for s in g.segments.values()}


def _edges(g):
    return {(u, v): d["kind"] for u, v, d in g.graph.edges(data=True)}


def test_fake_map_edges_follow_next(built):
    g, ids = built
    e = _edges(g)
    assert e[(ids[(2, -1)], ids[(3, -1)])] == "successor"
    assert len(g.segments) == 5
    s = g.segments[ids[(1, -1)]]
    assert (
        s.center[0][0] == 0.0
        and s.center[-1][0] == 20.0
        and (abs(s.center[1:] - s.center[:-1]) <= 2.0 + 1e-9).all()
    )


def test_lane_change_flag_respected(built):
    g, ids = built
    e = _edges(g)
    assert e[(ids[(1, -1)], ids[(1, -2)])] == "lane_change_right"
    assert e[(ids[(1, -2)], ids[(1, -1)])] == "lane_change_left"
    assert g.segments[ids[(1, -1)]].change_right and not g.segments[ids[(1, -1)]].change_left


def test_no_lane_change_edge_across_solid_line(built):
    g, ids = built
    e = _edges(g)
    assert (ids[(1, -2)], ids[(1, -3)]) not in e and (ids[(1, -3)], ids[(1, -2)]) not in e
    assert not g.segments[ids[(1, -3)]].change_left


def test_junction_edges_marked(built):
    g, ids = built
    assert _edges(g)[(ids[(1, -1)], ids[(2, -1)])] == "junction"
    assert g.in_junction(ids[(2, -1)])
    assert not g.in_junction(ids[(3, -1)])


def test_no_carla_import_in_planning_package():
    code = (
        "import sys; sys.modules['carla'] = None; import hybrid_av.planning as p, hybrid_av.planning.world_model,"
        " hybrid_av.planning.global_planner, hybrid_av.planning.lane_graph"
    )
    assert subprocess.run([sys.executable, "-c", code], check=False, capture_output=True).returncode == 0


def test_export_script_help():
    r = subprocess.run(
        [sys.executable, "scripts/export_lane_graph.py", "--help"], check=False, capture_output=True
    )
    assert r.returncode == 0


def test_graph_json_roundtrip_of_built_graph(built, tmp_path):
    from hybrid_av.planning.lane_graph import LaneGraph

    g, _ = built
    g.to_json(str(tmp_path / "g.json"))
    assert LaneGraph.from_json(str(tmp_path / "g.json")).graph.number_of_edges() == g.graph.number_of_edges()
