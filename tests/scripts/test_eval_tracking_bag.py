import importlib.util
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("trackeval")  # eval extra

from hybrid_av.config import load_dataclass
from hybrid_av.eval.synthetic_targets import make_scenario
from hybrid_av.eval.tracking_metrics import tracking_scores
from hybrid_av.tracking.imm import ImmConfig
from hybrid_av.tracking.tracker import Tracker, TrackerConfig

ROOT = Path(__file__).resolve().parents[2]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"scripts/{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def mods():
    import sys

    sys.path.insert(0, str(ROOT / "scripts"))
    return _load("detect_bag"), _load("eval_tracking_bag")


def write_synthetic_bag(db, path, sc):
    ts = db.typestore()
    items = []
    for t, boxes, ego, gt in zip(sc.t, sc.boxes, sc.ego, sc.gt, strict=True):
        ns = round(t * 1e9)
        stamp = ts.types["builtin_interfaces/msg/Time"](sec=ns // 10**9, nanosec=ns % 10**9)
        items.append((db.DETS, ns, "vision_msgs/msg/Detection3DArray", db.detections_msg(ts, stamp, boxes)))
        od = db.blank(ts, "nav_msgs/msg/Odometry")
        od.header.stamp = stamp
        od.pose.pose.position.x, od.pose.pose.position.y = ego.x, ego.y
        od.pose.pose.orientation.z, od.pose.pose.orientation.w = np.sin(ego.psi / 2), np.cos(ego.psi / 2)
        od.twist.twist.linear.x, od.twist.twist.linear.y, od.twist.twist.angular.z = ego.vx, ego.vy, ego.r
        items.append(("/carla/ego/ground_truth/odom", ns, "nav_msgs/msg/Odometry", od))
        tracks = []
        for o in gt:
            k = db.blank(ts, "hybrid_av_msgs/msg/Track", id=o.id, cls=int(o.cls), yaw=o.yaw)
            k.position.x, k.position.y, k.position.z = o.x, o.y, o.z
            k.size.x, k.size.y, k.size.z = o.length, o.width, o.height
            k.velocity.x, k.velocity.y = o.vx, o.vy
            tracks.append(k)
        arr = db.blank(ts, "hybrid_av_msgs/msg/TrackArray", tracks=tracks)
        arr.header.stamp = stamp
        items.append(("/carla/ground_truth/objects", ns, "hybrid_av_msgs/msg/TrackArray", arr))
    db.write_bag(path, items, ts)


def in_memory_scores(sc, filt):
    imm = load_dataclass(ImmConfig, ROOT / "configs/tracking/imm.yaml")
    tr = Tracker(TrackerConfig(filter=filt), [], imm)
    G, P = [], []
    for t, boxes, ego, gt in zip(sc.t, sc.boxes, sc.ego, sc.gt, strict=True):
        tr.predict(t)
        tr.update_boxes(t, boxes, ego)
        trk = tr.tracks()
        xy = lambda os: np.array([[o.x, o.y] for o in os]).reshape(-1, 2)
        G.append((np.array([o.id for o in gt], int), np.array([int(o.cls) for o in gt], int), xy(gt)))
        P.append((np.array([o.id for o in trk], int), np.array([int(o.cls) for o in trk], int), xy(trk)))
    return tracking_scores(G, P)


@pytest.mark.parametrize("filt", ["cv", "imm"])
def test_eval_script_on_synthetic_bag(mods, tmp_path, filt):
    db, ev = mods
    sc = make_scenario("straight_turn_brake", seed=3)
    write_synthetic_bag(db, tmp_path / "bag", sc)
    res = ev.main(["--bag", str(tmp_path / "bag"), "--filter", filt, "--out", str(tmp_path / "o")])
    want = in_memory_scores(sc, filt)
    for k, v in want.items():
        assert res[k] == pytest.approx(v, abs=1e-6), k
    assert res["scans"] == len(sc.t) and (tmp_path / "o" / f"tracking_{filt}.md").exists()
