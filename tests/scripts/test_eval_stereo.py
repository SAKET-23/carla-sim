import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from hybrid_av.sensors.stereo import synth_pair

ROOT = Path(__file__).resolve().parents[2]


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"scripts/{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


FB = 259.2  # f*B: fx 480, baseline 0.54
BINS = "0,10,20,40,60"


def write_folder(d, depth):
    for sub in ("left", "right", "depth"):
        (d / sub).mkdir(parents=True)
    left, right = synth_pair(depth, 480.0, 0.54, np.random.default_rng(0))
    Image.fromarray(left).save(d / "left/0.png")
    Image.fromarray(right).save(d / "right/0.png")
    np.save(d / "depth/0.npy", depth)


def test_eval_stereo_folder_bins(tmp_path):
    es = load("eval_stereo")
    write_folder(tmp_path, np.full((270, 480), 15.0, np.float32))
    r = es.main(
        ["--folder", str(tmp_path), "--range-bins", BINS, "--fx", "480", "--out", str(tmp_path / "r.json")]
    )
    b = {(x["lo"], x["hi"]): x for x in r["bins"]}
    assert b[(10, 20)]["n"] > 0 and b[(10, 20)]["mean_rel_err"] < 0.05
    assert b[(20, 40)]["n"] == 0
    assert r["hz"] > 0 and r["cpu_ms_per_frame"] > 0 and (tmp_path / "r.json").exists()


def test_eval_stereo_excludes_depth_over_100m(tmp_path):
    es = load("eval_stereo")
    depth = np.full((270, 480), 15.0, np.float32)
    depth[:, :240] = 150.0
    write_folder(tmp_path, depth)
    r = es.main(
        [
            "--folder",
            str(tmp_path),
            "--range-bins",
            "0,10,20,40,60,200",
            "--fx",
            "480",
            "--out",
            str(tmp_path / "r.json"),
        ]
    )
    assert all(x["n"] == 0 for x in r["bins"] if x["lo"] >= 60)


def test_eval_stereo_bag_uses_injected_reader(tmp_path):
    es = load("eval_stereo")
    depth = np.full((270, 480), 15.0, np.float32)
    left, right = synth_pair(depth, 480.0, 0.54, np.random.default_rng(0))
    frames = [(left, right, depth)] * 2
    one = es.main(
        ["--bag", "x", "--range-bins", BINS, "--fx", "480", "--out", str(tmp_path / "a.json")],
        reader=lambda: frames[:1],
    )
    two = es.main(
        ["--bag", "x", "--range-bins", BINS, "--fx", "480", "--out", str(tmp_path / "b.json")],
        reader=lambda: frames,
    )
    n = lambda r: sum(x["n"] for x in r["bins"])
    assert n(two) == 2 * n(one) > 0


def test_benchmark_learned_methods_are_subprocesses(tmp_path, monkeypatch):
    sb = load("stereo_benchmark")
    calls = []
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda cmd, **kw: calls.append((cmd, kw)) or subprocess.CompletedProcess(cmd, 0, "", ""),
    )
    sb.main(["--bag", "x", "--methods", "ffs,raft", "--out", str(tmp_path / "o.json")], reader=list)
    assert len(calls) == 2 and all(str(kw["cwd"]).startswith("/workspace/external/") for _, kw in calls)
    assert "raft" not in sys.modules
