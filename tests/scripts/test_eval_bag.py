import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

_SPEC = importlib.util.spec_from_file_location(
    "eval_bag", Path(__file__).resolve().parents[2] / "scripts/eval_bag.py"
)
eb = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(eb)


def hdr(sec, ns=0):
    return NS(stamp=NS(sec=sec, nanosec=ns))


def odom(sec, x, y):
    return NS(header=hdr(sec), pose=NS(pose=NS(position=NS(x=x, y=y))))


def fake(msgs):
    return lambda topics: ((t, n, m) for t, n, m in msgs if t in topics)


def test_ate_first_m_and_full(tmp_path):
    msgs = []
    for k in range(300):  # GT on x axis, 1 m/step; estimate drifts 0.1 m in y after 150 m
        msgs.append(("/gt", 0, odom(k, float(k), 0.0)))
        msgs.append(("/est", 0, odom(k, float(k), 0.0 if k <= 150 else 0.1)))
    out = tmp_path / "o.json"
    r = eb.main(["ate", "--bag", "x", "--est", "/est", "--gt", "/gt", "--out", str(out)], reader=fake(msgs))
    assert r["ate_first_m"] == 0.0 and abs(r["ate_full"] - 0.1 * np.sqrt(149 / 300)) < 1e-9 and out.exists()


def test_eval_bag_sections_flag(tmp_path):
    msgs = []
    for k in range(200):  # 1 m/step; the estimate is offset 0.5 m in y after 100 m
        msgs.append(("/gt", 0, odom(k, float(k), 0.0)))
        msgs.append(("/est", 0, odom(k, float(k), 0.0 if k < 100 else 0.5)))
    argv = ["ate", "--bag", "x", "--est", "/est", "--gt", "/gt", "--out", str(tmp_path / "o.json")]
    r = eb.main([*argv, "--sections", "a:0:100,b:100:200"], reader=fake(msgs))
    assert set(r["sections"]) == {"a", "b"}
    assert r["sections"]["a"]["ate"] == 0.0 and r["sections"]["b"]["ate"] == pytest.approx(0.5)
    assert r["sections"]["b"]["ate_aligned"] < 1e-9
    assert json.loads((tmp_path / "o.json").read_text())["sections"]["b"]["n"] == 100


def test_latency_joins_by_stamp(tmp_path):
    msgs = [
        (eb.LIDAR, 10_000_000_000, NS(header=hdr(1))), (eb.TRACKS, 10_020_000_000, NS(header=hdr(1))),
        (eb.LIDAR, 11_000_000_000, NS(header=hdr(2))), (eb.TRACKS, 11_040_000_000, NS(header=hdr(2))),
    ]  # fmt: skip
    r = eb.main(["latency", "--bag", "x", "--out", str(tmp_path / "l.json")], reader=fake(msgs))
    assert r["n"] == 2 and abs(r["p50"] - 30.0) < 1e-6


def test_tracks(tmp_path):
    def arr(sec, vx):
        t = NS(
            id=1, cls=0, position=NS(x=0, y=0, z=0), yaw=0, size=NS(x=4, y=2, z=1.5), velocity=NS(x=vx, y=0)
        )
        return NS(header=hdr(sec), tracks=[t])

    msgs = [(eb.TRACKS, 0, arr(1, 4.0)), (eb.GT_OBJECTS, 0, arr(1, 3.0))]
    r = eb.main(["tracks", "--bag", "x", "--out", str(tmp_path / "t.json")], reader=fake(msgs))
    assert r["vel_rmse_moving"] == pytest.approx(1.0)
