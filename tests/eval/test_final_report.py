import dataclasses
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import yaml

from hybrid_av.eval import final_report as fr
from hybrid_av.eval import stats
from hybrid_av.eval.final_bench import DEFAULT_MATRIX, load_matrix

FIX = Path(__file__).parents[1] / "fixtures/final_bench"
SPEC = load_matrix(DEFAULT_MATRIX)
TARGETS = Path(__file__).parents[2] / "configs/eval/targets.yaml"
ROWS = fr.load_rows(
    FIX
)  # fixture: configs A, B, C x nominal, wet_curve x seeds 100000-100009, backend "carla"


def _pair(rows, scope, pair="A-B"):
    return next(p for p in fr.paired_table(rows, SPEC) if p["pair"] == pair and p["scope"] == scope)


def test_wilson_edges():
    lo, hi = stats.wilson_ci(0, 20)
    assert abs(lo) < 1e-12 and hi > 0
    lo, hi = stats.wilson_ci(20, 20)
    assert abs(hi - 1) < 1e-12 and lo < 1


def test_cell_all_crashed_reports_na(monkeypatch):
    rows = [dataclasses.replace(r, crashed=True, success=False) for r in ROWS if r.config == "A"]
    monkeypatch.setattr(stats, "wilson_ci", lambda *a: pytest.fail("wilson_ci called"))
    c = fr.cell_table(rows, SPEC)[0]
    assert c["n"] == 0 and c["wilson"] is None and c["ds_ci"] is None


def test_mcnemar_no_discordant_is_p1():
    assert stats.mcnemar_exact([1, 0, 1], [1, 0, 1]) == 1.0
    assert _pair(ROWS, "wet_curve")["mcnemar_p"] == 1.0  # fixture: A and B identical on wet_curve


def test_bootstrap_single_pair():
    d, lo, hi = stats.paired_bootstrap_ci([5.0], [2.0])
    assert (d, lo, hi) == (3.0, 3.0, 3.0)


def test_cell_reports_n_and_crash_count():
    c = next(c for c in fr.cell_table(ROWS, SPEC) if (c["cell"], c["family"]) == ("B", "nominal"))
    assert (c["n"], c["n_crashed"], c["successes"]) == (9, 1, 6)  # crashed seed 100009 is not a success


def test_pair_drops_seed_crashed_on_either_side():
    p = _pair(ROWS, "nominal")
    assert (p["n_pairs"], p["dropped"], p["b_only"], p["a_only"]) == (9, 1, 2, 1)
    pooled = _pair(ROWS, "pooled")  # nominal 9 + wet_curve 10
    assert (pooled["n_pairs"], pooled["dropped"], pooled["b_only"], pooled["a_only"]) == (19, 1, 2, 1)


def test_holm_only_pooled_confirmatory():
    for p in fr.paired_table(ROWS, SPEC):
        assert (p["scope"] == "pooled") == p["confirmatory"]
        assert (p["holm_p"] is not None) == (p["scope"] == "pooled")


def test_holm_within_backend():
    lite = [dataclasses.replace(r, backend="litesim") for r in ROWS]
    both = fr.paired_table(ROWS + lite, SPEC)
    carla = [p for p in both if p["backend"] == "carla" and p["scope"] == "pooled"]
    assert len(carla) == 2  # A-B, B-C are the pairs the fixture has
    assert [p["holm_p"] for p in carla] == stats.holm([p["mcnemar_p"] for p in carla])
    alone = [p for p in fr.paired_table(ROWS, SPEC) if p["scope"] == "pooled"]
    assert [p["holm_p"] for p in alone] == [p["holm_p"] for p in carla]


def test_report_rejects_non_heldout_seed(tmp_path):
    shutil.copytree(FIX / "episodes", tmp_path / "episodes")
    p = next((tmp_path / "episodes").rglob("100000.json"))
    d = json.loads(p.read_text())
    d["seed"] = 50000
    p.write_text(json.dumps(d))
    with pytest.raises(ValueError, match="50000"):
        fr.load_rows(tmp_path)


def test_target_table_marks_miss(tmp_path):
    (tmp_path / "results/final").mkdir(parents=True)
    (tmp_path / "results/final/measured.json").write_text(json.dumps({"solve_ms_p99": 12}))
    t = {r["metric"]: r for r in fr.target_table(tmp_path / "results", TARGETS)}
    assert (t["solve time p99 (ms)"]["status"], t["solve time p99 (ms)"]["measured"]) == ("MISSED", 12)
    assert t["at-fault collisions, all suites"]["status"] == "not measured"


def test_targets_yaml_matches_design():
    got = {(t["area"], t["comparator"], t["target"]) for t in yaml.safe_load(TARGETS.read_text())}
    assert len(got) == 13
    assert got == {
        ("Safety", "==", 0), ("Control", "<", 10), ("System", "<", 80), ("Localisation", "<", 0.15),
        ("Localisation", "<", 0.5), ("Tracking (control)", "<", 0.25), ("Comfort", "<", 2.5),
        ("Detection", ">=", 0.8), ("Mapping", ">=", 0.7), ("Mapping", ">=", 10), ("Prediction", "<", 2.5),
        ("Scenarios", ">=", 0.9), ("Supervisor", "<", 0.5),
    }  # fmt: skip


def test_report_written(tmp_path):
    fr.write_report({"carla": FIX}, tmp_path, SPEC, TARGETS, tmp_path / "results")
    for f in ("report.md", "cells.csv", "pairs.csv", "targets.csv", "summary.json"):
        assert (tmp_path / f).is_file()
    for f in ("success_heatmap", "pairs_forest", "at_fault_bar", "targets"):
        assert (tmp_path / "plots" / f"{f}.png").stat().st_size > 0
    md = (tmp_path / "report.md").read_text()
    assert "backend carla, obs_mode ground_truth, runs 60, hardware" in md and "LITESIM: not run" in md
    assert "not measured" in md and "freeze tag" in md
    assert np.isfinite(json.loads((tmp_path / "summary.json").read_text())["cells"][0]["ds_mean"])
