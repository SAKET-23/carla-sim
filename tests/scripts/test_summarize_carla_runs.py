import importlib.util
import json
from pathlib import Path

_S = Path(__file__).resolve().parents[2] / "scripts"
spec = importlib.util.spec_from_file_location("summarize_carla_runs", _S / "summarize_carla_runs.py")
sc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sc)


def _run(root, rel, **kw):
    d = root / rel
    d.mkdir(parents=True)
    ep = {
        "scenario": "wet_curve",
        "seed": 7,
        "route_completion": 1.0,
        "driving_score": 100.0,
        "infractions": {"collision_vehicle": 0, "timeout": 0},
        "mpc_solve_ms_p50": 5.04,
        "mpc_solve_ms_p99": 12.04,
        "duration": 14.15,
        "policy_hash": "74e2c4e7ffff",
    } | kw
    (d / "metrics.json").write_text(
        json.dumps({"episode": ep})
    )  # nested form, as the evidence drives write it
    (d / "meta.json").write_text(json.dumps({"controller": "nmpc", "start_utc": "20261210T024435"}))


def test_rows_and_pass_rule(tmp_path):
    _run(tmp_path, "g/wet_curve_edited_7")
    _run(
        tmp_path,
        "g/town10hd_base_8",
        infractions={"collision_vehicle": 1, "timeout": 0},
        policy_hash="9c138d3a00",
    )
    (tmp_path / "g/crashed_9").mkdir()
    (tmp_path / "g/crashed_9/meta.json").write_text("{}")
    a, b, c = sc.summarize(tmp_path)
    assert (a["run"], a["status"], a["policy"], a["n_steps"], a["date"]) == ("g/crashed_9", "NO RESULT", "not recorded", "not recorded", "not recorded")  # fmt: skip
    assert b["status"] == "FAILED" and b["infractions"] == "collision_vehicle=1" and b["policy"] == "base"
    assert b["route_set"] == "Town10HD" and b["mpc_p99_ms"] == 12.0
    assert (
        c["status"] == "PASSED"
        and c["policy"] == "edited"
        and c["n_steps"] == 283
        and c["date"] == "2026-12-10"
    )
