import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from tests.infra.g1util import ROOT, run, stub

X0 = ROOT / "infra" / "runpod" / "x0"
SCRIPTS = ("regen_detection.sh", "resume_pointpillars.sh", "g3_close.sh", "ped_ab_check.sh", "mpc_timing.sh")
GOOD = (
    "2026-11-29 12:42:42,626   INFO  Train:   68/80 ( 85%) [   0/800 (  0%)]  Loss: 0.1431 (0.143)  "
    "LR: 5.110e-04  Time cost: 00:05/1:19:12 [00:06/105:36:16]  Acc_iter 53601   "
)


def _regen(tmp_path, **env):
    r = run(X0 / "regen_detection.sh", [], {"REGEN_DRY": "1", **env}, tmp_path / "bin")
    assert r.returncode == 0, r.stderr
    return [ln for ln in r.stdout.splitlines() if ln.startswith("dry:")]


def _gen(lines):
    return [ln for ln in lines if "gen_detection_dataset.py" in ln]


def test_regen_detection_dry_run_plan(tmp_path):
    lines = _regen(tmp_path)
    gen = _gen(lines)
    assert len(gen) == 6
    expect = {  # town: (port, split, frames)
        "Town01_Opt": (2000, "train", 1600),
        "Town03_Opt": (2000, "train", 1600),
        "Town02_Opt": (2000, "val", 800),
        "Town04_Opt": (4000, "train", 1600),
        "Town05_Opt": (4000, "train", 1600),
        "Town10HD_Opt": (4000, "test", 1000),
    }
    for town, (port, split, n) in expect.items():
        (cmd,) = [c for c in gen if f"--towns {town} " in c]
        assert f"--port {port} " in cmd and f"--split {split} " in cmd and f"--frames-per-town {n} " in cmd
        for flag in ("--seed 0", "--stride 10", "--warmup 50", "--vehicles 30", "--walkers 40"):
            assert flag in cmd
    assert [c for c in gen if "--split test" in c] == [c for c in gen if "Town10HD_Opt" in c]
    assert "merge_dataset_parts.py --kind det" in lines[-2]
    assert "prepare_pcdet.py --data /workspace/datasets/det" in lines[-1]


def test_ped_ab_check_dry_run(tmp_path):
    r = run(X0 / "ped_ab_check.sh", [], {"DRY": "1", "OUT": "/o"}, tmp_path / "bin")
    assert r.returncode == 0, r.stderr
    a, b = r.stdout.splitlines()
    for ln in (a, b):
        assert "--towns Town10HD_Opt " in ln and "--frames-per-town 200 " in ln
    assert a.endswith("--no-rendering") and "--out /o/no-rendering " in a
    assert b.endswith("--no-no-rendering") and "--out /o/no-no-rendering " in b


def test_regen_towns_limits(tmp_path):
    gen = _gen(_regen(tmp_path, REGEN_TOWNS="Town01_Opt,Town10HD_Opt"))
    assert len(gen) == 2 and "Town01_Opt" in gen[0] and "Town10HD_Opt" in gen[1]


def test_regen_extra_args_passthrough(tmp_path):
    gen = _gen(_regen(tmp_path, REGEN_EXTRA_ARGS="--images --walkers 50"))
    assert len(gen) == 6 and all(c.endswith("--images --walkers 50") for c in gen)
    assert not any("--images" in c for c in _gen(_regen(tmp_path)))


def _resume(tmp_path, train_ids=6400, log=GOOD, carla=False):
    data = tmp_path / "det"
    (data / "ImageSets").mkdir(parents=True, exist_ok=True)
    (data / "ImageSets" / "train.txt").write_text("".join(f"{i:06d}\n" for i in range(train_ids)))
    ckpt = tmp_path / "checkpoint_epoch_67.pth"
    ckpt.write_bytes(b"x")
    flog = tmp_path / "train.log"
    flog.write_text(f"warmup noise\n{log}\n")
    bindir = tmp_path / "bin"
    stub(bindir, "pgrep", f"exit {0 if carla else 1}")
    env = {"RESUME_DATA": str(data), "RESUME_CHECK_LOG": str(flog)}
    return run(X0 / "resume_pointpillars.sh", [str(ckpt)], env, bindir)


def test_resume_refuses_with_carla_running(tmp_path):
    r = _resume(tmp_path, carla=True)
    assert r.returncode != 0 and "CarlaUE4" in r.stderr


def test_resume_expects_epoch_68(tmp_path):
    assert _resume(tmp_path).returncode == 0
    for bad in (
        GOOD.replace("68/80", " 1/80"),
        GOOD.replace("/800", "/1000"),
        GOOD.replace("LR: 5.110e-04", "LR: 3.000e-04"),
    ):
        r = _resume(tmp_path, log=bad)
        assert r.returncode != 0 and "first Train" in r.stderr, bad


def test_resume_refuses_wrong_train_count(tmp_path):
    r = _resume(tmp_path, train_ids=6399)
    assert r.returncode != 0 and "6400" in r.stderr


def test_resume_launch_command(tmp_path):
    bindir = tmp_path / "bin"
    stub(bindir, "pgrep", "exit 1")
    stub(bindir, "python", f"echo '{GOOD}'")
    data = tmp_path / "det"
    (data / "ImageSets").mkdir(parents=True)
    (data / "ImageSets" / "train.txt").write_text("".join(f"{i:06d}\n" for i in range(6400)))
    ckpt = tmp_path / "c.pth"
    ckpt.write_bytes(b"x")
    env = {"RESUME_DATA": str(data), "RESUME_LOG": str(tmp_path / "t.log")}
    r = run(X0 / "resume_pointpillars.sh", [str(ckpt)], env, bindir)
    assert r.returncode == 0, r.stderr
    (cmd,) = [ln for ln in (bindir / "python.argv").read_text().splitlines() if "train_pcdet.py" in ln]
    assert f"--ckpt {ckpt} --ckpt_save_interval 1" in cmd and "--epochs 80" in cmd and "--batch_size 8" in cmd
    assert "--pcdet-root /workspace/venvs/src/OpenPCDet train --" in cmd and "--extra_tag g3" in cmd


def test_g3_close_collects_files(tmp_path):
    runs, eng, logs, out = (tmp_path / d for d in ("runs", "eng", "logs", "out"))
    (eng / "rtx-4000-ada").mkdir(parents=True)
    runs.mkdir()
    logs.mkdir()
    (runs / "detection_ap.json").write_text("{}")
    (runs / "trt_latency.json").write_text("{}")
    (eng / "rtx-4000-ada" / "pointpillars.plan").write_bytes(b"x" * 10)
    (logs / "x0_b5.log").write_text("log")
    env = {
        "G3_RUNS": str(runs),
        "G3_ENGINES": str(eng),
        "G3_LOGS": str(logs),
        "G3_CLOSE_OUT": str(out),
    }
    r = run(X0 / "g3_close.sh", [], env, tmp_path / "bin")
    assert r.returncode == 0, r.stderr
    assert (out / "detection_ap.json").exists() and (out / "trt_latency.json").exists()
    assert (out / "logs" / "x0_b5.log").exists()
    assert "pointpillars.plan" in (out / "engine_sizes.txt").read_text()
    (runs / "trt_latency.json").unlink()
    r = run(X0 / "g3_close.sh", [], env, tmp_path / "bin")
    assert r.returncode != 0 and "trt_latency.json" in r.stderr


def test_engine_path_expands_gpu_slug(monkeypatch):
    from hybrid_av.perception.trt_common import engine_path

    cfg = {"engine": "/e/${GPU_SLUG}/pp.plan"}
    monkeypatch.delenv("GPU_SLUG", raising=False)
    assert engine_path(cfg) == Path("/e/rtx-4000-ada/pp.plan")
    monkeypatch.setenv("GPU_SLUG", "a100")
    assert engine_path(cfg) == Path("/e/a100/pp.plan")


def test_detection_yaml_uses_slug():
    for f in ("detection3d.yaml", "segmentation.yaml"):
        assert "${GPU_SLUG}" in (ROOT / "configs" / "perception" / f).read_text()


@pytest.mark.parametrize("name", SCRIPTS)
def test_strict_mode_and_no_secrets(name):
    s = (X0 / name).read_text()
    assert "set -euo pipefail" in s
    assert not re.search(r"RUNPOD_API_KEY|api[_-]?key|token|secret", s, re.IGNORECASE)


@pytest.mark.skipif(shutil.which("docker") is None, reason="docker not available")
def test_shellcheck():
    files = [f"infra/runpod/x0/{n}" for n in SCRIPTS]
    cmd = ["docker", "run", "--rm", "-v", f"{ROOT}:/mnt", "-w", "/mnt", "koalaman/shellcheck:stable", *files]
    assert subprocess.run(cmd, check=False).returncode == 0


def test_mpc_timing_dry_run_matrix(tmp_path):
    out = tmp_path / "out"
    r = run(
        X0 / "mpc_timing.sh",
        ["--dry-run"],
        {"MPC_TIMING_PY": sys.executable, "OUT_DIR": str(out), "REPO": str(ROOT)},
        tmp_path / "bin",
    )
    assert r.returncode == 0, r.stderr
    lines = r.stdout.splitlines()
    assert lines[0] == (
        "header: case,threads,pinned,carla,n,p50_ms,p99_ms,max_ms,throttled_before,throttled_after,error"
    )
    cases = [ln.split() for ln in lines if ln.startswith("case:")]
    keys = {(c[1].split("_")[0], *(f.split("=")[1] for f in c[2:])) for c in cases}
    pins = {k[2] for k in keys}
    assert (
        len(cases) == len(keys) == 3 * 2 * len(pins) * 2
    )  # bare/nmpc/node x 1/4 threads x pins x carla no/yes
    assert {k[1] for k in keys} == {"1", "4"} and {k[3] for k in keys} == {"no", "yes"}
    assert pins in ({"no", "yes"}, {"n/a"})
    assert {k[0] for k in keys} == {"bare", "nmpc", "node"}
    assert not out.exists()  # a dry run writes nothing
