import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


bench_mpc, compare = _load("bench_mpc"), _load("compare_controllers")
FIELDS = {"controller", "n_ticks", "p50_ms", "p90_ms", "p99_ms", "p999_ms", "max_ms", "split", "soft_misses"}
FIELDS |= {"hard_misses", "histogram", "machine", "timing_settings"}


def _run(mod, tmp_path, *args):
    out = tmp_path / "m.json"
    mod.main([*args, "--steps", "300", "--metrics-out", str(out)])
    return json.loads(out.read_text())


def _check(m):
    assert FIELDS <= set(m)
    assert {"assembly_ms", "update_ms", "solve_ms"} == set(m["split"])
    assert m["n_ticks"] == 300
    assert m["p50_ms"] <= m["p90_ms"] <= m["p99_ms"] <= m["p999_ms"] <= m["max_ms"]
    assert {"cpu", "cores", "cpu_quota", "omp_num_threads", "openblas_num_threads", "versions"} <= set(
        m["machine"]
    )


def test_bench_outputs_all_fields(tmp_path):
    m = _run(bench_mpc, tmp_path)
    assert m["controller"] == "ltv"
    _check(m)
    pytest.importorskip("casadi")
    m = _run(_load("bench_nmpc"), tmp_path, "--backend", "ipopt")
    assert m["controller"] == "nmpc_ipopt"
    _check(m)


def test_percentiles_discard_first_50_ticks():
    t = np.concatenate([np.full(50, 1.0), np.full(250, 0.002)])  # s
    m = bench_mpc.summarise("x", t, {"assembly": t, "update": t, "solve": t})
    assert m["max_ms"] == pytest.approx(2.0) and m["n_ticks"] == 300
    assert m["soft_misses"] == 0 and m["hard_misses"] == 0
    m = bench_mpc.summarise("x", np.array([0.001] * 50 + [0.05, 0.02]), {})
    assert (m["soft_misses"], m["hard_misses"]) == (2, 1)


def test_apply_timing_settings_records_what_it_set(tmp_path, monkeypatch):
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    f = tmp_path / "t.json"
    f.write_text(json.dumps({"omp_num_threads": 1, "decision": "tune_threads"}))
    rec = bench_mpc.apply_timing_settings(str(f))
    assert rec["source"] == str(f) and rec["decision"] == "tune_threads"
    assert bench_mpc.machine_info()["omp_num_threads"] == 1


def test_missing_timing_settings_marks_mac_default(monkeypatch):
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    rec = bench_mpc.apply_timing_settings(None)
    assert rec["source"] == "mac_default" and rec["decision"] == "none"
    assert bench_mpc.apply_timing_settings("/nonexistent/x.json")["source"] == "mac_default"


def test_compare_refuses_mixed_settings(tmp_path, capsys):
    a = {"controller": "ltv", "machine": {"cpu": "a"}, "timing_settings": {"source": "mac_default"}}
    b = {**a, "controller": "nmpc_ipopt", "p50_ms": 1, "p99_ms": 2, "p999_ms": 3, "max_ms": 4}
    a |= {"p50_ms": 1, "p99_ms": 2, "p999_ms": 3, "max_ms": 4}
    pa, pb = tmp_path / "a.json", tmp_path / "b.json"
    pa.write_text(json.dumps(a)), pb.write_text(json.dumps(b))
    assert compare.main([str(pa), str(pb)]) == 0
    assert "nmpc_ipopt" in capsys.readouterr().out
    b["timing_settings"] = {"source": "x"}
    pb.write_text(json.dumps(b))
    with pytest.raises(SystemExit):
        compare.main([str(pa), str(pb)])
