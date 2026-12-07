import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location("run_x7_matrix", ROOT / "scripts/run_x7_matrix.py")
m = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(m)
CFG = ROOT / "configs/eval/x7_scenarios.yaml"


def test_matrix_counts():
    jobs = m.expand(m.load_config(CFG))
    assert len(jobs) == 700 + 192
    assert sum(j["fault"] is not None for j in jobs) == 192
    assert all(50000 <= j["seed"] <= 50049 for j in jobs)
    assert len({(j["family"], j["mode"], j["seed"], j["fault"]) for j in jobs}) == len(jobs)


def test_matrix_litesim_smoke(tmp_path, capsys):
    m.main(["--config", str(CFG), "--backend", "litesim", "--only", "lead_hard_brake",
            "--seeds", "50000", "2", "--out", str(tmp_path)])  # fmt: skip
    rows = [json.loads(line) for line in (tmp_path / "rows.jsonl").read_text().splitlines()]
    assert [r["seed"] for r in rows] == [50000, 50001]
    assert "lead_hard_brake" in capsys.readouterr().out
    assert "lead_hard_brake" in (tmp_path / "table.md").read_text()


def test_tables_only_rebuilds_from_rows(tmp_path):
    (tmp_path / "rows.jsonl").write_text(
        json.dumps({"family": "nominal", "mode": "l4", "seed": 50000, "fault": None, "success": True, "at_fault": 0,
                        "unavoidable": 0, "min_ttc": 9.0, "peak_decel": 1.0, "peak_jerk": 1.0, "states": {"NOMINAL": 5.0},
                        "detection": {}, "mrm_stop": None, "mrm_lateral": None}) + "\n")  # fmt: skip
    out = tmp_path / "o"
    m.main(
        [
            "--config",
            str(CFG),
            "--backend",
            "litesim",
            "--tables-only",
            "--in",
            str(tmp_path),
            "--out",
            str(out),
        ]
    )
    assert "nominal" in (out / "table.md").read_text()


def test_seed_guard_rejects_heldout(tmp_path):
    import pytest

    with pytest.raises(SystemExit):
        m.main(["--config", str(CFG), "--backend", "litesim", "--only", "nominal", "--seeds", "100000", "1",
                "--out", str(tmp_path)])  # fmt: skip


def test_matrix_policy_flag_uses_checkpoint(tmp_path):
    ck = ROOT / "results/litesim/phase3/actor_final.pt"
    m.main(["--config", str(CFG), "--backend", "litesim", "--only", "lead_hard_brake", "--seeds", "50000", "1",
            "--policy", str(ck), "--out", str(tmp_path)])  # fmt: skip
    row = json.loads((tmp_path / "rows.jsonl").read_text().splitlines()[0])
    assert row["policy"] == "actor_final"


def test_unprotected_left_stops_clear_of_the_cross_lane():
    # R12: the shipped policy stopped with its nose 0.6 m inside the cross lane and was clipped (50037, 50038)
    ck = ROOT / "results/litesim/phase3/actor_final.pt"
    cfg = m.load_config(CFG)
    for seed in (50037, 50038):
        row = m.litesim_episode(
            {"family": "unprotected_left", "mode": "l4", "seed": seed, "fault": None}, cfg, policy=ck
        )
        assert row["at_fault"] == 0, seed


def test_evidence_seed_writes_a_pack_with_supervisor_states(tmp_path):
    from hybrid_av.viz.evidence.pack import Pack

    m.main(["--config", str(CFG), "--backend", "litesim", "--only", "lead_hard_brake", "--seeds", "50000", "1",
            "--evidence-seeds", "50000", "--out", str(tmp_path)])  # fmt: skip
    p = Pack(tmp_path / "evidence" / "lead_hard_brake_l4_50000")
    assert p.manifest["mode"] == "l4" and p.manifest["occlusion_cap"] is True and p.manifest["seed"] == 50000
    assert {"ego", "actors", "mpc", "supervisor"} <= set(p.manifest["streams"])
    assert p.get("supervisor", 0)[0] == 0 and p.at("speed", 5) > 0
