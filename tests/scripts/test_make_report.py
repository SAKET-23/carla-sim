import importlib.util
import json
import subprocess
import sys

from tests.eval.synth import make_bench


def test_report_h_table_has_holm_column(tmp_path):
    make_bench(tmp_path / "b")
    subprocess.run(
        [
            sys.executable,
            "scripts/make_report.py",
            "--bench",
            str(tmp_path / "b"),
            "--out",
            str(tmp_path / "o"),
        ],
        check=True,
    )
    t5 = (tmp_path / "o/table5.md").read_text()
    assert "raw p" in t5 and "Holm p" in t5 and "verdict" in t5
    assert all(f"H{i}" in t5 for i in range(1, 9))
    assert all((tmp_path / "o" / f"table{i}.md").exists() for i in (1, 3, 4, 5))


_spec = importlib.util.spec_from_file_location("make_report", "scripts/make_report.py")
mr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mr)

N = 20


def _rows(method, fam, ok, ds=80.0, route_set=""):
    """One row per seed; ok[i] = 1 means success."""
    return [
        {"method": method, "family": fam, "seed": 60000 + i, "driving_score": ds, "failed": 1 - o,
         "crashed": 0, "collisions": 0, "max_lat_accel_ratio": 0.5, "route_set": route_set}
        for i, o in enumerate(ok)
    ]  # fmt: skip


def _t5(rows, tmp_path):
    out = {}
    for line in mr.table5(rows, tmp_path).splitlines()[2:]:
        c = [x.strip() for x in line.strip("|").split("|")]
        out[(c[0], c[1])] = c
    return out


def _known_rows(m6a_nominal_ds):
    one = [1] * N
    rows = _rows("M0", "nominal", one)
    for f in ("wet", "merge"):
        rows += _rows(f"M3_{f}", "nominal", one) + _rows(f"M6a_{f}", "nominal", one, m6a_nominal_ds)
    # H3 wet: 10 discordant, all for M3 -> p = 2 * 0.5**10; H3 merge: 8 -> 2 * 0.5**8
    rows += _rows("M0", "wet_curve", [0] * 10 + [1] * 10) + _rows("M3_wet", "wet_curve", one)
    rows += _rows("M0", "merge_deadlock", [0] * 8 + [1] * 12) + _rows("M3_merge", "merge_deadlock", one)
    # H6 wet: M5 identical to M3 -> p = 1; H6 merge: M5 not run -> enters Holm with p = 1
    rows += _rows("M5_wet", "wet_curve", one)
    # H8 wet: 6 discordant for M3 -> p = 2 * 0.5**6; H8 merge: 1 discordant -> p = 1
    rows += _rows("M6a_wet", "wet_curve", [0] * 6 + [1] * 14)
    rows += _rows("M6a_merge", "merge_deadlock", [0] + [1] * 19)
    return rows


def test_table5_known_discordant_counts_and_holm_family(tmp_path):
    rows = _known_rows(80.0)
    t = _t5(rows, tmp_path)
    # sorted p: .00195 (H3 wet), .00781 (H3 merge), .03125 (H8 wet), then three p = 1 (H6 wet, H6 merge, H8 merge)
    assert (t["H3", "wet_curve"][3], t["H3", "wet_curve"][4]) == ("0.0020", "0.0117")
    assert (t["H3", "merge_deadlock"][3], t["H3", "merge_deadlock"][4]) == ("0.0078", "0.0391")
    assert (t["H8", "wet_curve"][3], t["H8", "wet_curve"][4]) == ("0.0312", "0.1250")
    assert t["H6", "wet_curve"][4] == "1.0000" and t["H8", "merge_deadlock"][4] == "1.0000"
    assert (
        t["H6", "merge_deadlock"][3] == "-" and t["H6", "merge_deadlock"][4] == "1.0000"
    )  # missing M5: p = 1
    assert t["H3", "wet_curve"][6] == "supported" and t["H3", "merge_deadlock"][6] == "supported"
    assert t["H6", "wet_curve"][6] == "not significant" and t["H6", "merge_deadlock"][6] == "not run"
    assert t["H8", "wet_curve"][6] == "supported (non-inferior)"


def test_per_family_method_names_give_numeric_h3(tmp_path):
    make_bench(tmp_path / "b")
    t = _t5(mr.load_rows(tmp_path / "b"), tmp_path)
    for fam in ("wet_curve", "merge_deadlock"):
        float(t["H3", fam][3])  # raw p numeric, not "-"
        float(t["H6", fam][3])
        assert t["H8", fam][3] != "-" and t["H7", fam][6] != "not run"
    assert all(t["H5", f"nominal ({f})"][5] != "-" for f in ("wet_curve", "merge_deadlock"))


def test_h8_needs_retention_lower_bound(tmp_path):
    rows = _known_rows(100.0)  # M6a nominal DS 20 points above M3: lower bound < -5
    t = _t5(rows, tmp_path)
    assert t["H8", "wet_curve"][6] == "not shown"


def test_pair_ignores_route_set_rows():
    rows = _rows("M0", "nominal", [1] * 5, 80.0) + _rows("M3_wet", "nominal", [1] * 5, 80.0)
    rows += _rows("M0", "nominal", [0] * 3, 0.0, route_set="town10hd")
    a, b, *_ = mr._pair(rows, "M3_wet", "M0", "nominal")
    assert len(a) == 5 and (a - b).tolist() == [0.0] * 5
    assert len(mr._cell(rows, "M0", "nominal", "town10hd")) == 3


def test_h5_uses_median_difference(tmp_path):
    ds = [80.0] * 17 + [0.0] * 3  # M3 drops 3 of 20 seeds to 0: mean diff -12, median diff 0
    rows = _rows("M0", "nominal", [1] * N, 80.0)
    rows += [
        {**r, "method": "M3_wet", "driving_score": d} for r, d in zip(_rows("M3_wet", "nominal", [1] * N), ds)
    ]
    eff = _t5(rows, tmp_path)["H5", "nominal (wet_curve)"][5]
    assert eff.startswith(("+0.0 ", "-0.0 "))


def test_table4_reports_policy_steps(tmp_path):
    (tmp_path / "edits/M3_x").mkdir(parents=True)
    (tmp_path / "edits/M3_x/summary.json").write_text(json.dumps(
        {"accepted": True, "iterations": 1, "env_steps": {"gates": 4000, "rollouts": 1000, "other": 7}}))  # fmt: skip
    t = mr.table4(tmp_path)
    assert "B_edit [policy steps]" in t and "| 2500 |" in t
