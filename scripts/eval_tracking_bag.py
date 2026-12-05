"""Replay the tracker on a recorded bag and score it against the ground-truth objects (topics/tracking.md 4.6).

    uv run python scripts/eval_tracking_bag.py --bag PATH --filter cv|imm --out DIR

Inputs: /perception/detections3d (boxes in base_link), /carla/ego/ground_truth/odom, /carla/ground_truth/objects.
Writes DIR/tracking_<filter>.json and .md: HOTA, DetA, AssA, MOTA, MOTP, IDF1, ID switches, speed RMSE (bar < 0.5 m/s).
Boxes only: radar returns are not replayed (shortcut: the radar update needs the radar topics, add when TRK-09 asks).
"""

import argparse
import dataclasses
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import detect_bag as db

from hybrid_av.config import load_dataclass
from hybrid_av.eval.tracking_metrics import tracking_scores, velocity_errors
from hybrid_av.tracking.imm import ImmConfig
from hybrid_av.tracking.tracker import Tracker, TrackerConfig
from hybrid_av.types import EgoState, ObjectClass, ObjectState

EGO, GT = "/carla/ego/ground_truth/odom", "/carla/ground_truth/objects"
IMM_YAML = db.ROOT / "configs/tracking/imm.yaml"
SPEED_BAR = 0.5


def ego_from_odom(m) -> EgoState:
    p, tw, q = m.pose.pose.position, m.twist.twist, m.pose.pose.orientation
    psi = 2 * math.atan2(q.z, q.w)
    return EgoState(db.stamp_ns(m) * 1e-9, p.x, p.y, psi, tw.linear.x, tw.linear.y, tw.angular.z)


def objects_from_msg(m) -> tuple[ObjectState, ...]:
    return tuple(
        ObjectState(int(t.id), ObjectClass(t.cls), t.position.x, t.position.y, t.position.z, t.yaw,
                    t.size.x, t.size.y, t.size.z, t.velocity.x, t.velocity.y)
        for t in m.tracks
    )  # fmt: skip


def load_scans(read):
    """(t, boxes, ego, gt) per detections stamp that has an ego and a ground-truth message with the same stamp."""
    dets, ego, gt = {}, {}, {}
    for topic, _, m in read({db.DETS, EGO, GT}):
        {db.DETS: dets, EGO: ego, GT: gt}[topic][db.stamp_ns(m)] = m
    return [
        (k * 1e-9, db.boxes_from_msg(dets[k]), ego_from_odom(ego[k]), objects_from_msg(gt[k]))
        for k in sorted(dets.keys() & ego.keys() & gt.keys())
    ]


def replay(scans, filt, imm=None, match_m=3.0) -> dict:
    tr = Tracker(TrackerConfig(filter=filt), [], imm or load_dataclass(ImmConfig, IMM_YAML))
    G, P, T, GR = [], [], [], []
    dt = float(np.median(np.diff([s[0] for s in scans]))) if len(scans) > 1 else 0.05
    for t, boxes, ego, gt in scans:
        tr.predict(t)
        tr.update_boxes(t, boxes, ego)
        trk = tr.tracks()
        xy = lambda os: np.array([[o.x, o.y] for o in os]).reshape(-1, 2)
        G.append((np.array([o.id for o in gt], int), np.array([int(o.cls) for o in gt], int), xy(gt)))
        P.append((np.array([o.id for o in trk], int), np.array([int(o.cls) for o in trk], int), xy(trk)))
        matched = []
        for o in trk:  # nearest ground truth of the same class, as run_litesim does
            near = [g for g in gt if g.cls == o.cls]
            g = min(near, key=lambda g: math.hypot(o.x - g.x, o.y - g.y), default=None)
            if g is not None and math.hypot(o.x - g.x, o.y - g.y) < match_m:
                matched.append(dataclasses.replace(o, id=g.id, x=o.x - ego.x, y=o.y - ego.y))
        T.append(tuple(matched))
        GR.append(tuple(dataclasses.replace(g, x=g.x - ego.x, y=g.y - ego.y) for g in gt))
    ve = velocity_errors(T, GR, dt, bins=((0, 50),))[(0, 50)]
    return {**tracking_scores(G, P), "speed_rmse": ve["rmse"], "speed_n": ve["n"], "scans": len(scans)}


def table(res, filt) -> str:
    ok = res["speed_rmse"] < SPEED_BAR
    keys = ("HOTA", "DetA", "AssA", "MOTA", "MOTP", "IDF1", "IDSW")
    return "\n".join([
        f"# Tracking replay, filter {filt}, {res['scans']} scans", "",
        "| " + " | ".join(keys) + " | speed RMSE (m/s) | bar | outcome |",
        "|" + "---|" * (len(keys) + 3),
        "| " + " | ".join(f"{res[k]:.3f}" if k != "IDSW" else str(res[k]) for k in keys)
        + f" | {res['speed_rmse']:.3f} | < {SPEED_BAR} | {'PASSED' if ok else 'FAILED'} |", "",
    ])  # fmt: skip


def main(argv=None, read=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--bag", required=True)
    ap.add_argument("--filter", choices=["cv", "imm"], required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    scans = load_scans(read or (lambda topics: db.read_bag(a.bag, topics)))
    if not scans:
        raise SystemExit("no scan has detections, ego odometry and ground truth with one stamp")
    res = replay(scans, a.filter)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / f"tracking_{a.filter}.json").write_text(json.dumps(res, indent=1))
    (a.out / f"tracking_{a.filter}.md").write_text(table(res, a.filter))
    print(table(res, a.filter))
    return res


if __name__ == "__main__":
    main()
