import importlib.util
import json
from pathlib import Path

import numpy as np

_SPEC = importlib.util.spec_from_file_location(
    "slam_benchmark", Path(__file__).resolve().parents[2] / "scripts/slam_benchmark.py"
)
sb = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(sb)

KEYS = {
    "ate_unaligned", "ate_aligned", "rpe_trans_pct", "rpe_rot_deg_per_100m",
    "drift_per_km", "ms_per_scan", "status", "failure_reason",
}  # fmt: skip


def _gt(tmp_path):
    t = np.arange(400) * 0.1
    th = t / 10
    g = np.c_[
        t,
        20 * np.sin(th),
        20 * (1 - np.cos(th)),
        0.1 * t,
        np.zeros(400),
        np.zeros(400),
        np.sin(th / 2),
        np.cos(th / 2),
    ]
    p = tmp_path / "gt.tum"
    np.savetxt(p, g)
    return p, g


def _run(tmp_path, method, monkeypatch, fn):
    gt, _ = _gt(tmp_path)
    monkeypatch.setitem(sb.METHODS, method, fn)
    out = tmp_path / "out"
    rc = sb.main(["--method", method, "--bag", str(tmp_path / "bag"), "--gt", str(gt), "--out", str(out)])
    return rc, out


def _shifted(bag, gt):
    e = gt.copy()
    e[:, 1] += 0.1
    return e


def test_runner_on_synthetic_bag(tmp_path, monkeypatch):
    rc, out = _run(tmp_path, "kiss_icp", monkeypatch, _shifted)
    m = json.loads((out / "metrics.json").read_text())
    assert rc == 0 and m["status"] == "ok"
    assert abs(m["ate_unaligned"] - 0.1) < 1e-6 and m["ate_aligned"] < 1e-6
    assert (out / "traj.tum").exists() and (out / "log.txt").exists()


def test_failed_method_recorded(tmp_path, monkeypatch):
    def boom(bag, gt):
        raise RuntimeError("build missing")

    rc, out = _run(tmp_path, "fast_lio2", monkeypatch, boom)
    m = json.loads((out / "metrics.json").read_text())
    assert rc == 0 and m["status"] == "failed" and "build missing" in m["failure_reason"]


def test_metrics_json_schema(tmp_path, monkeypatch):
    _, out = _run(tmp_path, "kiss_icp", monkeypatch, _shifted)
    assert set(json.loads((out / "metrics.json").read_text())) == KEYS


def test_unbuilt_external_method_fails_not_raises(tmp_path):
    gt, _ = _gt(tmp_path)
    rc = sb.main(["--method", "lio_sam", "--bag", "nope", "--gt", str(gt), "--out", str(tmp_path / "o")])
    m = json.loads((tmp_path / "o/metrics.json").read_text())
    assert rc == 0 and m["status"] == "failed" and m["failure_reason"]


def test_kiss_slam_registered(tmp_path):
    gt, _ = _gt(tmp_path)
    assert "kiss_slam" in sb.METHODS
    rc = sb.main(
        [
            "--method",
            "kiss_slam",
            "--bag",
            str(tmp_path / "nope"),
            "--gt",
            str(gt),
            "--out",
            str(tmp_path / "o"),
        ]
    )
    m = json.loads((tmp_path / "o/metrics.json").read_text())
    assert rc == 0 and m["status"] == "failed" and "implemented in" not in m["failure_reason"]
