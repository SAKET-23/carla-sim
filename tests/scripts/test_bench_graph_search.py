import importlib.util
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    "bench_graph_search", Path(__file__).resolve().parents[2] / "scripts/bench_graph_search.py"
)
bench = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(bench)


def test_bench_graph_search_outputs_fields(tmp_path):
    out = tmp_path / "p1_e1.json"
    res = bench.run(sizes=(300,), pairs=10, out=str(out))
    assert out.exists()
    r = res["300"]
    for k in (
        "nodes",
        "dijkstra_p50_ms",
        "dijkstra_p99_ms",
        "astar_p50_ms",
        "astar_p99_ms",
        "cost_equal_frac",
    ):
        assert k in r
    assert 0.0 <= r["cost_equal_frac"] <= 1.0
