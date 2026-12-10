import json
import subprocess
import sys

import numpy as np


def test_cli_writes_outputs(tmp_path):
    subprocess.run(
        [
            sys.executable,
            "scripts/run_scenario.py",
            "--family",
            "wet_curve",
            "--seed",
            "50000",
            "--source",
            "constant",
            "--out",
            str(tmp_path),
        ],
        check=True,
    )
    run = next(tmp_path.iterdir())
    assert {"trace.npz", "metrics.json", "episode.png"} <= {p.name for p in run.iterdir()}
    assert "route_completion" in json.loads((run / "metrics.json").read_text())
    assert np.load(run / "trace.npz")["z"].shape[1] == 24


def run_cli(*args):
    return subprocess.run(
        [sys.executable, "scripts/run_scenario.py", *args], check=False, capture_output=True, text=True
    )


def test_cli_policy_source_runs(tmp_path):
    r = run_cli(
        "--family", "nominal", "--seed", "50000",
        "--source", "policy:results/litesim/phase3/actor_final.pt",
        "--ticks", "40", "--out", str(tmp_path),
    )  # fmt: skip
    assert r.returncode == 0 and "policy:results/litesim/phase3/actor_final.pt" in r.stdout
    run = next(tmp_path.iterdir())
    assert json.loads((run / "metrics.json").read_text())["policy_hash"].startswith("9c138d3a")
    assert json.loads((run / "config.json").read_text())["args"]["policy_hash"].startswith("9c138d3a")


def test_cli_policy_source_missing_file_is_an_error(tmp_path):
    r = run_cli("--source", "policy:nope.pt", "--out", str(tmp_path))
    assert r.returncode != 0 and "nope.pt" in r.stderr


def test_wet_curve_constant_run_off_road_is_recorded(tmp_path):
    """Seed 2 still leaves its lane (seed 0 stopped doing so once the stack knew the road was wet)."""
    subprocess.run(
        [
            sys.executable,
            "scripts/run_scenario.py",
            "--family",
            "wet_curve",
            "--seed",
            "2",
            "--source",
            "constant",
        ]
        + ["--out", str(tmp_path)],
        check=True,
    )
    m = json.loads((next(tmp_path.iterdir()) / "metrics.json").read_text())
    assert m["infractions"]["off_road_m"] > 0


def test_cli_refuses_heldout_seed_without_purpose(tmp_path):
    r = run_cli("--family", "nominal", "--seed", "100100", "--ticks", "5", "--out", str(tmp_path))
    assert r.returncode != 0 and "held out" in r.stderr
    assert not any(tmp_path.iterdir())


def test_cli_heldout_seed_with_purpose_is_ledgered(tmp_path):
    ledger = tmp_path / "ledger.jsonl"
    r = run_cli(
        "--family",
        "nominal",
        "--seed",
        "100100",
        "--ticks",
        "5",
        "--out",
        str(tmp_path / "runs"),
        "--heldout-purpose",
        "test",
        "--heldout-ledger",
        str(ledger),
    )
    assert r.returncode == 0, r.stderr
    row = json.loads(ledger.read_text().splitlines()[0])
    assert row["purpose"] == "test" and row["seed_min"] == row["seed_max"] == 100100
