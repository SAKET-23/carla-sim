import importlib.util
import json
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
_SPEC = importlib.util.spec_from_file_location("bag_meta", ROOT / "scripts/bag_meta.py")
bag_meta = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(bag_meta)

RIG = ROOT / "configs/sensors/slam_capture.yaml"
ARGS = {
    "world_dt": 0.005,
    "town": "Town10HD_Opt",
    "scenario": "nominal",
    "seed": 3,
    "weather": "ClearNoon",
    "bg_vehicles": 20,
    "bg_walkers": 20,
    "sequence": "slam_urban_loop",
}


def _git(repo, *a):
    subprocess.run(["git", "-C", str(repo), *a], check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path):
    r = tmp_path / "repo"
    r.mkdir()
    _git(r, "init", "-q")
    (r / "f.txt").write_text("x")
    _git(r, "add", "f.txt")
    _git(r, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "c")
    return r


@pytest.fixture
def bag(tmp_path):
    b = tmp_path / "bag"
    (b / "sub").mkdir(parents=True)
    (b / "metadata.yaml").write_text("a: 1\n")
    (b / "sub/x.mcap").write_bytes(bytes(range(256)))
    return b


def test_meta_has_rig_noise_githash(bag, repo):
    m = bag_meta.write_meta(bag, RIG, ARGS, repo)
    head = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
    assert m["git_hash"] == head and m["dirty"] is False
    assert m["rig"]["file"] == "slam_capture.yaml" and len(m["rig"]["sha256"]) == 64
    assert {k: m[k] for k in ARGS} == ARGS
    assert m["utc_time"].endswith("Z")
    assert set(m["files"]) == {"metadata.yaml", "sub/x.mcap"}  # not bag_meta.json itself
    assert json.loads((bag / "bag_meta.json").read_text()) == m
    (repo / "f.txt").write_text("changed")
    assert bag_meta.write_meta(bag, RIG, ARGS, repo)["dirty"] is True


def test_noise_attributes_written_to_metadata(bag, repo):
    """SL-T02: the rig's noise block appears in bag_meta.json."""
    bag_meta.write_meta(bag, RIG, ARGS, repo)
    written = json.loads((bag / "bag_meta.json").read_text())["rig"]["noise"]
    assert written == yaml.safe_load(RIG.read_text())["noise"]
    assert written["imu"]["gyro_stddev"] == 0.00244


def test_checksums_detect_corruption(bag, repo):
    bag_meta.write_meta(bag, RIG, ARGS, repo)
    assert bag_meta.verify_meta(bag) == []
    f = bag / "sub/x.mcap"
    data = bytearray(f.read_bytes())
    data[10] ^= 0xFF
    f.write_bytes(bytes(data))
    assert bag_meta.verify_meta(bag) == ["sub/x.mcap"]
    (bag / "metadata.yaml").unlink()
    assert bag_meta.verify_meta(bag) == ["metadata.yaml", "sub/x.mcap"]
