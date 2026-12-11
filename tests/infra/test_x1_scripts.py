import os
import re
import shutil
import subprocess

import pytest

from tests.infra.g1util import ROOT

X1 = ROOT / "infra" / "runpod" / "x1"
NAMES = (
    "servers.sh",
    "restart_carla.sh",
    "b1_zero_shot.sh",
    "b7_matrix.sh",
    "latency_run.sh",
    "policy_vs_expert.sh",
)


def _run(name, args, **env):
    e = {**os.environ, "X1_DRY": "1", **env}
    return subprocess.run(["bash", str(X1 / name), *args], env=e, capture_output=True, text=True, check=False)


def test_x1_scripts_pass_seed_explicitly():
    for n in ("b1_zero_shot.sh", "b7_matrix.sh", "latency_run.sh"):
        for ln in (X1 / n).read_text().splitlines():
            if re.search(r"ros2 launch|stack\.launch|eval_policy\.py", ln) and "--check-seeds" not in ln:
                assert "seed:=" in ln or "--bench" in ln or "LAUNCH=(" in ln, (n, ln)
    assert "seed:=$SEED" in (X1 / "latency_run.sh").read_text()
    r = _run("latency_run.sh", ["ground_truth", "9900"])
    assert r.returncode == 0 and "seed:=9900" in r.stdout and "max_ticks:=2000" in r.stdout
    assert _run("latency_run.sh", ["ground_truth"]).returncode != 0
    assert _run("latency_run.sh", ["ground_truth", "100000"]).returncode != 0


def test_x1_scripts_strict_mode_and_never_root_carla():
    for n in NAMES:
        s = (X1 / n).read_text()
        assert "set -euo pipefail" in s, n
        assert "CarlaUE4" not in s, n  # CARLA starts only through start_carla.sh (runuser -u carla)
    assert "runuser -u carla --" in (ROOT / "infra/runpod/start_carla.sh").read_text()


def test_servers_script_rejects_k_over_the_measured_limit():
    r = _run("servers.sh", ["7"])
    assert r.returncode == 1 and "outside 1..3" in r.stderr
    assert _run("servers.sh", ["0"]).returncode == 1


def test_servers_prints_port_list_and_tm_ports():
    r = _run("servers.sh", ["3"])
    assert r.returncode == 0 and r.stdout.strip().splitlines()[-1] == "2000,3000,4000"
    assert "--port 4000 (CARLA_TM_PORT=10000)" in r.stdout


def test_restart_stops_then_starts_the_port():
    r = _run("restart_carla.sh", ["3000"])
    assert r.stdout.splitlines() == ["dry: stop_carla.sh --port 3000", "dry: start_carla.sh --port 3000"]


def test_pipeline_scripts_record_media_and_hold_autostop():
    for n in ("b1_zero_shot.sh", "b7_matrix.sh", "latency_run.sh"):
        assert "--record" in (X1 / n).read_text() and "autostop.hold" in (X1 / n).read_text(), n
    r = _run("b1_zero_shot.sh", ["2000,3000"])
    assert "--servers 2000,3000" in r.stdout and "--record" in r.stdout and "--seed 9900" in r.stdout
    r = _run("b7_matrix.sh", ["2000"])
    assert "x1_validation.yaml" in r.stdout and "--record" in r.stdout and "--seed 9950" in r.stdout
    assert "--record" not in _run("b7_matrix.sh", ["2000"], X1_MEDIA="0").stdout


@pytest.mark.skipif(shutil.which("shellcheck") is None, reason="shellcheck not installed")
def test_x1_scripts_shellcheck_clean():
    assert subprocess.run(["shellcheck", *[str(X1 / n) for n in NAMES]], check=False).returncode == 0


def test_policy_vs_expert_dry_run_lists_both_sources_on_three_scenarios():
    r = subprocess.run(
        ["bash", str(X1 / "policy_vs_expert.sh"), "--dry-run", "2000"],
        capture_output=True,
        text=True,
        check=False,
    )
    lines = r.stdout.splitlines()
    assert (
        r.returncode == 0 and len(lines) == 6 and len({ln.split("--out ")[1].split()[0] for ln in lines}) == 6
    )
    assert sum("--source policy:results/litesim/heldout/policies/base_policy.pt" in ln for ln in lines) == 3
    assert (
        sum("--route-set town10hd" in ln for ln in lines) == 2
        and sum("wet_curve" in ln.split("--out")[0] for ln in lines) == 2
    )


def test_maneuvers_dry_run_lists_five_seeds_and_one_recording_per_maneuver():
    r = subprocess.run(
        ["bash", str(X1 / "maneuvers.sh")],
        env={**os.environ, "DRY": "1"},
        capture_output=True,
        text=True,
        check=False,
    )
    lines = r.stdout.splitlines()
    assert r.returncode == 0 and len(lines) == 18
    assert all(
        f"--route-set maneuver --controller" not in ln and "--safety --junction-gap" in ln for ln in lines
    )
    for fam in ("merge_deadlock", "lane_change_gap", "unprotected_left"):
        mine = [ln for ln in lines if f"--family {fam} " in ln]
        assert sorted(re.search(r"--seed (\d+)", ln).group(1) for ln in mine if "--record " not in ln) == [
            str(s) for s in range(9970, 9975)
        ]
        (rec,) = [ln for ln in mine if "--record " in ln]
        assert "--seed 9970 " in rec and "--record-views chase,bev" in rec
        assert ("--planner frenet" in mine[0]) == (fam == "lane_change_gap")
    assert "set -euo pipefail" in (X1 / "maneuvers.sh").read_text()
