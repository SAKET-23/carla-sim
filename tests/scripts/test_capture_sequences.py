import os
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
SEQ = ROOT / "configs/capture/sequences.yaml"
CAPTURE = ROOT / "infra/runpod/x0/capture.sh"
RIGS = {"v1": "carla_rig.yaml", "v2": "carla_rig_v2.yaml", "slam_capture": "slam_capture.yaml"}
FIELDS = {
    "name", "town", "rig", "rig_groups", "world_dt", "scenario", "seed", "weather", "bg", "route",
    "max_ticks", "topics", "planning",
}  # fmt: skip


def _seqs() -> dict[str, dict]:
    return {s["name"]: s for s in yaml.safe_load(SEQ.read_text())["sequences"]}


def _rig_groups(rig: str) -> set[str]:
    sensors = yaml.safe_load((ROOT / "configs/sensors" / RIGS[rig]).read_text())["sensors"]
    return {s.get("group", "base") for s in sensors}


def test_sequences_schema():
    entries = yaml.safe_load(SEQ.read_text())["sequences"]
    names = [e["name"] for e in entries]
    assert len(names) == len(set(names))
    by = _seqs()
    for e in entries:
        assert set(e) == FIELDS, e["name"]
        assert e["rig"] in RIGS
        assert set(e["rig_groups"]) <= _rig_groups(e["rig"]), e["name"]
        assert 0 <= e["seed"] < 100000, e["name"]  # training seeds only
        assert isinstance(e["weather"], (str, dict))
        assert set(e["bg"]) == {"vehicles", "walkers"}
        assert e["route"] is None or set(e["route"]) == {"town", "start", "goal"}
        rig_dt = (
            yaml.safe_load((ROOT / "configs/sensors" / RIGS[e["rig"]]).read_text()).get("world") or {}
        ).get("dt")
        assert e["world_dt"] == (rig_dt or 0.05), e["name"]
        assert e["topics"] and isinstance(e["planning"], bool)
    for n in ("slam_urban_loop", "slam_suburb_long", "slam_highway", "slam_night_rain", "slam_dynamic_heavy",
              "coverage_town10hd", "coverage_town03", "traffic_10min"):  # fmt: skip
        assert n in by
    assert isinstance(by["slam_night_rain"]["weather"], dict)
    assert (
        by["slam_dynamic_heavy"]["bg"]["vehicles"] == 100
        and by["slam_dynamic_heavy"]["town"] == "Town10HD_Opt"
    )
    t = by["traffic_10min"]
    assert (t["town"], t["weather"], t["bg"], t["rig"]) == (
        "Town03_Opt",
        "ClearNoon",
        {"vehicles": 20, "walkers": 20},
        "v2",
    )
    assert set(t["rig_groups"]) == {"base", "stereo", "labels", "radars"}
    assert by["coverage_town10hd"]["max_ticks"] == 12000 and by["coverage_town03"]["max_ticks"] == 18000
    assert t["max_ticks"] == 12000
    assert by["coverage_town03"]["world_dt"] == 0.05 and by["coverage_town10hd"]["world_dt"] == 0.05
    cams = [e for n, e in by.items() if n.startswith("cam_")]
    assert sorted(by) == sorted(set(by))
    assert {n for n in by if n.startswith("cam_")} == {
        f"cam_{t}_{w}"
        for t in ("Town03_Opt", "Town10HD_Opt")
        for w in ("ClearNoon", "ClearNight", "HardRainNoon")
    }
    assert all(e["max_ticks"] == 600 and e["rig"] == "v2" for e in cams)
    scn = {n for n in by if n.startswith("scn_")}
    assert scn == {f"scn_{s}_{i}" for s in ("nominal", "wet_curve", "merge_deadlock") for i in (0, 1)}
    assert all(by[n]["rig"] == "v1" for n in scn)
    d = by["x4_depth_street"]  # X4 A17: the stereo + depth-camera street for the TSDF experiments
    assert (d["town"], d["rig"], d["max_ticks"], d["bg"]) == (
        "Town10HD_Opt",
        "v2",
        300,
        {"vehicles": 0, "walkers": 0},
    )
    assert set(d["rig_groups"]) == {"base", "stereo"}
    assert not any(n.startswith("fleet") for n in by)  # fleet runs belong to X3


def test_scn_routes_match_carla_routes_yaml():
    table = yaml.safe_load((ROOT / "configs/scenarios/carla_routes.yaml").read_text())
    for name, e in _seqs().items():
        if not name.startswith("scn_"):
            continue
        assert e["max_ticks"] == 1200, name  # B3: at most 1,200
        entry = table.get(f"{e['scenario']}_{e['seed']}") or table[e["scenario"]]
        if isinstance(entry, list):
            entry = entry[e["seed"] % len(entry)]
        assert e["route"] == {k: entry[k] for k in ("town", "start", "goal")}, name
        assert e["town"] == entry["town"], name


def test_list_and_recorder_checks(tmp_path):
    env = {**os.environ, "PYTHON": sys.executable, "BAG_ROOT": str(tmp_path)}
    r = subprocess.run(["bash", str(CAPTURE), "--list"], env=env, capture_output=True, text=True, check=False)
    assert r.returncode == 0 and r.stdout.split() == list(_seqs())
    assert not list(tmp_path.iterdir())
    src = CAPTURE.read_text()  # the real path cannot run here: static checks
    assert "kill -0" in src and "metadata.yaml" in src


def test_capture_script_strict_mode_and_shellcheck(tmp_path):
    """Strict mode and shellcheck are the static tests of tests/infra/test_scripts_static.py (they glob infra/**.sh);
    here: the dry run lists the topics of the yaml and starts nothing."""
    assert "set -euo pipefail" in CAPTURE.read_text()
    env = {**os.environ, "CAPTURE_DRY": "1", "PYTHON": sys.executable, "BAG_ROOT": str(tmp_path)}
    for name in ("traffic_10min", "scn_wet_curve_1", "slam_night_rain"):
        r = subprocess.run(["bash", str(CAPTURE), name], env=env, capture_output=True, text=True, check=False)
        assert r.returncode == 0, r.stderr
        e = _seqs()[name]
        for topic in e["topics"]:
            assert topic in r.stdout, topic
        assert "/carla/ground_truth/objects" in r.stdout and "/autonomy/*" in r.stdout
        assert f"rig:={e['rig']}" in r.stdout and f"seed:={e['seed']}" in r.stdout
        assert f"bg_vehicles:={e['bg']['vehicles']}" in r.stdout
        assert "mcap" in r.stdout  # default storage, to confirm in A14
        assert not list(tmp_path.iterdir())  # dry: nothing recorded or created
    r = subprocess.run(["bash", str(CAPTURE), "nope"], env=env, capture_output=True, text=True, check=False)
    assert r.returncode != 0
    r = subprocess.run(["bash", str(CAPTURE)], env=env, capture_output=True, text=True, check=False)
    assert r.returncode != 0
