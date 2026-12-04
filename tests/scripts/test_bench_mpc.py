import importlib.util
import json
from pathlib import Path

_SPEC = importlib.util.spec_from_file_location(
    "bench_mpc", Path(__file__).resolve().parents[2] / "scripts/bench_mpc.py"
)
bench = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(bench)


def _run(tmp_path, exp):
    out = tmp_path / f"{exp}.json"
    bench.main(["--exp", exp, "--quick", "--out", str(out)])
    return json.loads(out.read_text())


def test_bench_outputs_all_fields(tmp_path):
    r = _run(tmp_path, "c1_02")
    assert {"experiment", "bars", "crossing", "stopped", "summary"} <= set(r)
    assert {"source", "mu", "max_lateral", "collision", "yield_slack_after_settling", "video"} <= set(
        r["crossing"][0]
    )
    assert {"v_kmh", "mu", "max_lateral", "gap", "collisions", "yield_slack_after_settling", "video"} <= set(
        r["stopped"][0]
    )
    r = _run(tmp_path, "c1_03")
    assert {"terminal_stop", "mu", "gap", "collisions", "peak_decel", "slack_max", "video"} <= set(
        r["runs"][0]
    )
    r = _run(tmp_path, "c1_04")
    assert {"variant", "first_step_delta", "first_step_ax", "collision"} <= set(r["infeasible_start"][0])
    assert {"variant", "ttc", "collision", "min_gap", "first_step_delta", "first_step_ax", "video"} <= set(
        r["cut_in"][0]
    )
    r = _run(tmp_path, "c1_06")
    assert {"load_avg", "legacy_p99_ms", "rows"} <= set(r)
    assert {"J", "corridor", "p50_ms", "p99_ms"} <= set(r["rows"][0])
