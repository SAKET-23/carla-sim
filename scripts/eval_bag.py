"""Evaluate a recorded rosbag2: `ate` (P1), `tracks` (P4) or `latency` (P3) of Plan/07-evaluation/metrics.md; writes JSON.

Latency caveat: nothing publishes /diagnostics, so it is computed from the bag's receive timestamps (recorder wall
time) of the LiDAR cloud and the track array, joined by header.stamp; it includes DDS + recorder queueing noise.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from hybrid_av.eval.ate import associate, ate_first_m, ate_rmse, ate_section, rpe_percent, section_masks
from hybrid_av.eval.metrics import perception_latency, track_velocity_rmse
from hybrid_av.types import ObjectClass, ObjectState

LIDAR, TRACKS, GT_OBJECTS = "/carla/ego/lidar/points", "/perception/tracks3d", "/carla/ground_truth/objects"


def read_bag(bag: str, topics: set[str]):
    """Yield (topic, recv_time_ns, msg) from a rosbag2 directory; ROS is imported here only."""
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message

    r = rosbag2_py.SequentialReader()
    r.open(rosbag2_py.StorageOptions(uri=bag, storage_id=""), rosbag2_py.ConverterOptions("", ""))
    types = {t.name: get_message(t.type) for t in r.get_all_topics_and_types() if t.name in topics}
    while r.has_next():
        topic, data, t_ns = r.read_next()
        if topic in types:
            yield topic, t_ns, deserialize_message(data, types[topic])


def _ns(m) -> int:
    return m.header.stamp.sec * 10**9 + m.header.stamp.nanosec


def _objects(m) -> list[ObjectState]:
    return [
        ObjectState(int(t.id), ObjectClass(t.cls), t.position.x, t.position.y, t.position.z, t.yaw,
                    t.size.x, t.size.y, t.size.z, t.velocity.x, t.velocity.y)
        for t in m.tracks
    ]  # fmt: skip


def ate(reader, est_topic: str, gt_topic: str, first_m: float, sections: dict | None = None) -> dict:
    est, gt = {}, {}
    for topic, _, m in reader({est_topic, gt_topic}):
        (est if topic == est_topic else gt)[_ns(m)] = (m.pose.pose.position.x, m.pose.pose.position.y)
    gk = sorted(gt)
    ge = np.array([gt[k] for k in gk])
    ek = sorted(est)
    i, j = associate(np.array(ek) * 1e-9, np.array(gk) * 1e-9, max_dt=1e-6)  # identical sim stamps
    e, g = np.array([est[ek[k]] for k in i]), ge[j]
    if not len(e):
        raise SystemExit("no estimate/ground-truth pair shares a stamp")
    res = {
        "n": len(e),
        "ate_first_m": ate_first_m(e, g, first_m, align=False),  # primary: the map frame is already anchored
        "ate_first_m_aligned": ate_first_m(e, g, first_m, align=True),  # xy only: SE(2) alignment
        "ate_full": ate_rmse(e, g, align=False),
        "rpe_percent": rpe_percent(e, g),
        "first_m": first_m,
    }
    if sections:
        res["sections"] = {
            k: {
                "n": int(m.sum()),
                "ate": ate_section(e, g, m, align=False),
                "ate_aligned": ate_section(e, g, m, align=True),
            }
            for k, m in section_masks(g, sections).items()
        }
    return res


def tracks(reader) -> dict:
    trk, gt = {}, {}
    for topic, _, m in reader({TRACKS, GT_OBJECTS}):
        (trk if topic == TRACKS else gt)[_ns(m)] = _objects(m)
    ks = sorted(trk.keys() & gt.keys())
    tr, go = [trk[k] for k in ks], [gt[k] for k in ks]
    # ego position is not recorded on these topics: range filter needs it, so it is skipped (gate only)
    return {
        "frames": len(ks),
        "vel_rmse_moving": track_velocity_rmse(tr, go, moving_only=True),
        "vel_rmse_all": track_velocity_rmse(tr, go, moving_only=False),
    }


def latency(reader) -> dict:
    lidar, out = {}, {}
    for topic, t_ns, m in reader({LIDAR, TRACKS}):
        d = lidar if topic == LIDAR else out
        d.setdefault(_ns(m), t_ns * 1e-9)
    return {**perception_latency(lidar, out), "source": "bag receive time"}


def main(argv=None, reader=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cmd", choices=["ate", "tracks", "latency"])
    ap.add_argument("--bag", required=True)
    ap.add_argument("--est", default="/localization/ego_state")
    ap.add_argument("--gt", default="/carla/ego/ground_truth/odom")
    ap.add_argument("--first-m", type=float, default=100.0)
    ap.add_argument("--sections", help="name:start_m:end_m,... ATE per GT arc-length span")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    rd = reader or (lambda topics: read_bag(a.bag, topics))
    secs = (
        {n: (float(b), float(c)) for n, b, c in (x.split(":") for x in a.sections.split(","))}
        if a.sections
        else None
    )
    res = {
        "ate": lambda: ate(rd, a.est, a.gt, a.first_m, secs),
        "tracks": lambda: tracks(rd),
        "latency": lambda: latency(rd),
    }[a.cmd]()
    a.out.write_text(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    main()
