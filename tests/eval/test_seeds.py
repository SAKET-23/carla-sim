import csv
import json

from hybrid_av.eval.seeds import check_seed_isolation


def write_run(d, seeds):
    (d / "attempts/iter_1").mkdir(parents=True)
    with open(d / "rows.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "seed"])
        w.writerows([["m", s] for s in seeds])
    (d / "attempts/iter_1/gates.json").write_text(json.dumps({"seeds": seeds}))
    (d / "config.json").write_text(json.dumps({"ppo": {"seed_range": [0, 9900]}}))


def test_check_seed_isolation_flags_100000(tmp_path):
    write_run(tmp_path / "g", seeds=[50010, 100000])
    assert "100000" in check_seed_isolation([tmp_path / "g"])[0]


def test_check_seed_isolation_passes_dev_and_validation(tmp_path):
    write_run(tmp_path / "v", seeds=[50000, 60049])
    assert check_seed_isolation([tmp_path / "v"]) == []


def test_check_seed_isolation_allow_by_dir_name(tmp_path):
    write_run(tmp_path / "heldout_a", seeds=[100000])
    assert check_seed_isolation([tmp_path / "heldout_a"])
    assert check_seed_isolation([tmp_path / "heldout_a"], allow=("heldout_a",)) == []


def test_check_seed_isolation_flags_ppo_seed_range(tmp_path):
    write_run(tmp_path / "t", seeds=[1])
    (tmp_path / "t/config.json").write_text(json.dumps({"ppo": {"seed_range": [0, 100001]}}))
    assert "100000" in check_seed_isolation([tmp_path / "t"])[0]


def test_eval_policy_check_seeds_exit_code(tmp_path):
    import subprocess
    import sys

    write_run(tmp_path / "g", seeds=[100000])
    write_run(tmp_path / "ok", seeds=[60000])
    run = lambda d: subprocess.run(
        [sys.executable, "scripts/eval_policy.py", "--check-seeds", str(d)], check=False
    )
    assert run(tmp_path / "g").returncode == 1 and run(tmp_path / "ok").returncode == 0
