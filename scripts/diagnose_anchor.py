"""Diagnose the KISS-ICP anchor error: yaw vs along-track offset vs stamp lag (X4 A1).

Bag mode needs the X0/G3 bag with raw /kiss/odometry and ground truth (ROS imports are inside main()).
`--npz-est/--npz-gt` read arrays t, x, y (psi optional) instead.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from hybrid_av.eval.anchor import classify, fit_anchor, replay_core
from hybrid_av.eval.ate import associate, ate_first_m


def _fit_dict(est, gt, first_m):
    f = fit_anchor(est, gt, first_m)
    return {**f.__dict__, "class": classify(f), "ate_first_m": ate_first_m(est, gt, first_m)}


def diagnose(est: np.ndarray, gt: np.ndarray, dt: float, first_m: float | None = 100.0) -> dict:
    """est: raw poses anchored exactly at the ground truth of the first stamp; both (N, 2), same stamps."""
    step = (
        gt[1] - gt[0]
    )  # one tick of travel at the anchor; shortcut: anchors before the start are extrapolated
    scan = {k: ate_first_m(est + k * step, gt, first_m) for k in range(-2, 3)}
    f = fit_anchor(est, gt, first_m)
    return {
        "fit": _fit_dict(est, gt, first_m),
        "shift_scan_ate": scan,
        "best_k": min(scan, key=scan.get),  # est shifted by k ticks fits best: the anchor stamp was off by -k
        "d_along_over_tick": f.d_along / float(np.linalg.norm(step)),
        "speed_tick_m": float(np.linalg.norm(step)),
        "dt": dt,
    }


def _yaw(q) -> float:
    return float(np.arctan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y**2 + q.z**2)))


def _bag_msgs(bag: str, est_topic: str, gt_topic: str):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from eval_bag import read_bag

    out = {est_topic: [], gt_topic: []}
    for topic, t_ns, m in read_bag(bag, {est_topic, gt_topic}):
        p = m.pose.pose
        stamp = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        out[topic].append((t_ns * 1e-9, stamp, p.position.x, p.position.y, _yaw(p.orientation)))
    return out[est_topic], out[gt_topic]


def _anchored(odom, gt):
    """KISS poses anchored exactly: translated and rotated so the first one equals the ground truth at its stamp."""
    g = np.array([m[1:] for m in gt])
    o = np.array([m[1:] for m in odom])
    t0 = o[0, 0]
    gx, gy, gp = (np.interp(t0, g[:, 0], g[:, i]) for i in (1, 2, 3))  # shortcut: heading interp ignores wrap
    d = gp - o[0, 3]
    c, s = np.cos(d), np.sin(d)
    xy = np.c_[o[:, 1] - o[0, 1], o[:, 2] - o[0, 2]] @ np.array([[c, s], [-s, c]]) + [gx, gy]
    gi = np.c_[np.interp(o[:, 0], g[:, 0], g[:, 1]), np.interp(o[:, 0], g[:, 0], g[:, 2])]
    return o[:, 0], xy, gi


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bag")
    ap.add_argument("--est-topic", default="/kiss/odometry")
    ap.add_argument("--gt-topic", default="/carla/ego/ground_truth/odom")
    ap.add_argument("--npz-est", type=Path)
    ap.add_argument("--npz-gt", type=Path)
    ap.add_argument("--first-m", type=float, default=100.0)
    ap.add_argument("--dt", type=float, default=0.05)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    extra = {}
    if a.npz_est:
        e, g = np.load(a.npz_est), np.load(a.npz_gt)
        i, j = associate(e["t"], g["t"], max_dt=a.dt / 2)
        est, gt = np.c_[e["x"], e["y"]][i], np.c_[g["x"], g["y"]][j]
    else:
        odom, gtm = _bag_msgs(a.bag, a.est_topic, a.gt_topic)
        _, est, gt = _anchored(odom, gtm)
        t0 = odom[0][1]
        before = [m for m in gtm if m[0] <= odom[0][0]]
        extra = {
            "first_odom_stamp": t0,
            "first_odom_recv": odom[0][0],
            "newest_gt_stamp_before_first_odom": before[-1][1] if before else None,
            "newest_gt_recv_before_first_odom": before[-1][0] if before else None,
            "replay_core_ate_first_m": ate_first_m(
                replay_core(gtm, odom)[:, 1:], gt[: len(replay_core(gtm, odom))], a.first_m
            ),
        }
    res = {**diagnose(est, gt, a.dt, a.first_m), **extra}
    res["exact_stamp_ate_first_m"] = res["fit"]["ate_first_m"]
    print(json.dumps(res, indent=2))
    a.out.write_text(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    main()
