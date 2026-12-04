import importlib.util
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    "bench_lattice", Path(__file__).resolve().parents[2] / "scripts/bench_lattice.py"
)
bench = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(bench)


def test_bench_lattice_outputs_fields(tmp_path):
    out = tmp_path / "p3_e5.json"
    res = bench.run(counts=(100,), objects=(0, 4), reps=3, out=str(out))
    assert out.exists() and set(res) == {"100x0", "100x4"}
    for r in res.values():
        assert {"candidates", "objects", "p50_ms", "p99_ms"} <= set(r)
        assert r["candidates"] == 100 and r["p50_ms"] > 0
