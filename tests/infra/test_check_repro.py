import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))
import check_repro as cr

from hybrid_av.eval.final_bench import DEFAULT_MATRIX, load_matrix
from hybrid_av.eval.final_report import write_report

ROOT = Path(__file__).parents[2]
FIX = ROOT / "tests/fixtures/final_bench"
D1, D2 = "a" * 64, "b" * 64


def _git(root, *a):
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *a], cwd=root, check=True, capture_output=True
    )


def _commit(root, msg):
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "--allow-empty", "-m", msg)


@pytest.fixture
def repo(tmp_path):
    _git(tmp_path, "init", "-q")
    return tmp_path


def _pins_tree(root, ros_from, lock_digest=f"sha256:{D1}"):
    (root / "infra/runpod").mkdir(parents=True)
    (root / "infra/dev").mkdir(parents=True)
    (root / "infra/runpod/Dockerfile").write_text(f"FROM nvidia/cuda:12@sha256:{D1}\n")
    (root / "infra/dev/Dockerfile.ros-dev").write_text(f"FROM {ros_from}\n")
    (root / "uv.lock").write_text("lock")
    (root / "pyproject.toml").write_text('"carla==0.9.16" "torch==2.14.1"')
    lock = {
        "images": {"cuda": {"ref": "nvidia/cuda:12", "digest": f"sha256:{D1}"}, "ros": {"ref": "ros:x", "digest": lock_digest}},
        "wheels": {}, "carla_server": {"tarball": "", "sha256": ""}, "uv_lock_sha256": cr._sha(root / "uv.lock"),
    }  # fmt: skip
    (root / "infra/pins.lock.json").write_text(json.dumps(lock))


def test_pins_flags_unpinned_from(tmp_path):
    _pins_tree(tmp_path, "ros:x")
    assert any("no @sha256" in m for m in cr.pins(tmp_path))
    _pins_tree(tmp_path / "ok", f"ros:x@sha256:{D1}")
    assert cr.pins(tmp_path / "ok") == []


def test_pins_pending_when_lock_digest_empty(tmp_path, capsys):
    _pins_tree(tmp_path, "ros:x", lock_digest="")
    assert not any("ros:x" in m for m in cr.pins(tmp_path))
    assert "pending (A7 step 6, pod)" in capsys.readouterr().out


def test_pins_digest_mismatch(tmp_path):
    _pins_tree(tmp_path, f"ros:x@sha256:{D1}", lock_digest=f"sha256:{D2}")
    assert any("ros:x" in m and "differs" in m for m in cr.pins(tmp_path))


def test_pins_uv_lock_changed(tmp_path):
    _pins_tree(tmp_path, f"ros:x@sha256:{D1}")
    (tmp_path / "uv.lock").write_text("changed")
    assert any("uv.lock" in m for m in cr.pins(tmp_path))


def test_hygiene_flags_plan_and_docs(repo):
    for f in ("Plan/x.md", "docs/y.md"):
        (repo / f).parent.mkdir()
        (repo / f).write_text("hello")
    _commit(repo, "c")
    assert len([m for m in cr.hygiene(repo, tag=None) if "Plan/ or docs/" in m]) == 2


def test_hygiene_secret_patterns(repo):
    lines = ["k = 'sk-" + "ant-abc'", "t = 'ghp" + "_abc'", "a = 'AKIA" + "ABC'", "-----BEGIN RSA PRIVATE " + "KEY-----",
             "api_key = '" + "x" * 24 + "'"]  # fmt: skip
    for i, ln in enumerate(lines):
        (repo / f"s{i}.txt").write_text(ln)
    (repo / "ok.yml").write_text("token: ${{ secrets.GITHUB_TOKEN }}\nx = 1\n")
    _commit(repo, "c")
    flagged = {m.split(":")[0] for m in cr.hygiene(repo, tag=None) if "secret" in m}
    assert flagged == {f"s{i}.txt" for i in range(5)}


def test_hygiene_trailer_after_freeze(repo, capsys):
    _commit(repo, "early\n\nCo-Authored-By: someone <a@b.c>")
    _git(repo, "tag", "bench-x")
    assert cr.hygiene(repo, tag="bench-x") == [] and "warn" in capsys.readouterr().out
    _commit(repo, "late\n\nCo-Authored-By: someone <a@b.c>")
    assert any("after the freeze tag" in m for m in cr.hygiene(repo, tag="bench-x"))


def test_tables_regenerate_equal(tmp_path):
    (tmp_path / "results/final").mkdir(parents=True)
    shutil.copytree(FIX / "episodes", tmp_path / "results/final/carla/episodes")
    write_report({"carla": tmp_path / "results/final/carla"}, tmp_path / "results/final/report",
                 load_matrix(DEFAULT_MATRIX), ROOT / "configs/eval/targets.yaml", tmp_path / "results")  # fmt: skip
    assert cr.tables(tmp_path) == []
    p = next((tmp_path / "results/final/carla/episodes").rglob("100001.json"))
    d = json.loads(p.read_text())
    d["success"] = not d["success"]
    p.write_text(json.dumps(d))
    assert cr.tables(tmp_path)


def test_make_targets_exist():
    assert (
        subprocess.run(
            ["make", "-n", "test", "lint", "repro-check"], cwd=ROOT, capture_output=True, check=False
        ).returncode
        == 0
    )
