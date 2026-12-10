"""Run one SLAM method on a bag and score it against a TUM ground truth (X4 A4).

Writes <out>/traj.tum, metrics.json and log.txt. A failing method records status "failed" and its reason; exit code stays 0.
A method is `fn(bag: Path, gt: (N, 8) TUM array) -> (M, 8) TUM trajectory`. External programs run via infra/slam/run_<method>.sh
(`bash run_<method>.sh BAG OUT_DIR`, must leave OUT_DIR/traj.tum); only kiss_icp, kiss_slam and own_graph import their package (reads every PointCloud2 topic of the bag).
"""

import argparse
import json
import subprocess
import time
import traceback
from pathlib import Path

import numpy as np

from hybrid_av.eval import ate

ROOT = Path(__file__).resolve().parents[1]
EXTRA: dict = {}  # method-specific extras (KISS-SLAM closures), written to extra.json


def read_tum(p: Path) -> np.ndarray:
    return np.loadtxt(p, ndmin=2)


def _external(name: str):
    def run(bag: Path, gt: np.ndarray) -> np.ndarray:
        script = ROOT / "infra/slam" / f"run_{name}.sh"
        if not script.exists():
            raise RuntimeError(f"{script.name} missing (runner not written yet)")
        out = Path(bag).parent / f"{Path(bag).name}.{name}_out"
        out.mkdir(exist_ok=True)
        r = subprocess.run(
            ["bash", str(script), str(bag), str(out)], check=False, capture_output=True, text=True
        )
        if r.returncode:
            raise RuntimeError(f"{script.name} exit {r.returncode}: {(r.stderr or r.stdout)[-300:]}")
        if (
            out / "cpu.txt"
        ).exists():  # containers play the bag in real time: CPU seconds of the run, not wall time, give ms per scan
            EXTRA["cpu_s"] = float((out / "cpu.txt").read_text().split()[1])
        return read_tum(out / "traj.tum")

    return run


def _scans(bag: Path):
    """Yield (stamp s, (N, 3) float64 points) for every PointCloud2 message of the bag."""
    from rosbags.highlevel import AnyReader

    with AnyReader([Path(bag)]) as r:
        cons = [c for c in r.connections if c.msgtype == "sensor_msgs/msg/PointCloud2"]
        for con, t_ns, raw in r.messages(connections=cons):
            m = r.deserialize(raw, con.msgtype)
            pts = np.frombuffer(m.data, "<f4").reshape(-1, m.point_step // 4)[:, :3]
            yield t_ns / 1e9, pts.astype(np.float64)


def _tum_row(t: float, P: np.ndarray) -> list:
    from scipy.spatial.transform import Rotation

    return [t, *P[:3, 3], *Rotation.from_matrix(P[:3, :3]).as_quat()]


def _kiss_icp(bag: Path, gt: np.ndarray) -> np.ndarray:
    """KISS-ICP (kiss-icp 1.x, default config, no deskew: zero per-point time) on the bag's PointCloud2 scans."""
    from kiss_icp.config import load_config
    from kiss_icp.kiss_icp import KissICP

    cfg = load_config(None)
    cfg.data.deskew = False  # the 1.3 default divides by the per-point time span, which is 0 here (NaN)
    odom, rows = KissICP(cfg), []
    for t, pts in _scans(bag):
        odom.register_frame(pts, np.zeros(len(pts)))
        rows.append(_tum_row(t, odom.last_pose))
    return np.array(rows)


def _kiss_slam(bag: Path, gt: np.ndarray) -> np.ndarray:
    """KISS-SLAM 0.0.2 (KISS-ICP + MapClosures + pose graph) offline; loop-closed poses in the first-scan frame.

    Also fills EXTRA: accepted closures and how many are false (the two local maps never come within 3 m in the ground truth).
    """
    from kiss_slam.config import load_config
    from kiss_slam.slam import KissSLAM

    cfg = load_config(None)
    cfg.odometry.preprocessing.deskew = False  # no per-point time; see _kiss_icp
    slam, stamps = KissSLAM(cfg), []
    for t, pts in _scans(bag):
        slam.process_scan(pts, np.zeros(len(pts)))
        stamps.append(t)
    slam.generate_new_node()
    slam.local_map_graph.erase_last_local_map()
    poses, _ = slam.fine_grained_optimization()
    if len(poses) != len(stamps):
        raise RuntimeError(f"{len(poses)} poses for {len(stamps)} scans")
    # scan indices of each local map, to look up where a closure's two maps really were
    n, spans = 0, {}
    for lm in slam.local_map_graph.local_maps():
        k = len(lm.local_trajectory) - 1
        spans[lm.id] = (n, n + max(k, 1))
        n += k
    xy = np.c_[np.interp(stamps, gt[:, 0], gt[:, 1]), np.interp(stamps, gt[:, 0], gt[:, 2])]

    def near(i, j):
        a, b = (xy[spans[k][0] : spans[k][1] + 1] for k in (i, j))
        return np.linalg.norm(a[:, None] - b[None], axis=2).min()

    d = [float(near(i, j)) for i, j in slam.closures]
    scans = [
        max(spans[i][1], spans[j][1]) for i, j in slam.closures
    ]  # scan index at which the later map closed
    EXTRA.update(
        closures=len(d),
        false_closures=sum(x > 3.0 for x in d),
        closure_min_gt_dist_m=d,
        closure_scan_idx=scans,
    )
    return np.array([_tum_row(t, P) for t, P in zip(stamps, poses, strict=True)])


def _not_yet(name: str, task: str):
    def run(bag, gt):
        raise RuntimeError(f"{name} is implemented in {task}")

    return run


METHODS = {
    "kiss_icp": _kiss_icp,
    "kiss_slam": _kiss_slam,
    "own_graph": _not_yet("own_graph", "A10/A16"),
    **{m: _external(m) for m in
       ["genz_icp", "slam_toolbox", "fast_lio2", "genz_lio", "lio_sam", "rtabmap_stereo", "rtabmap_rgbd", "rtabmap_lidar"]},
}  # fmt: skip

_NULLS = dict.fromkeys(
    ["ate_unaligned", "ate_aligned", "rpe_trans_pct", "rpe_rot_deg_per_100m", "drift_per_km", "ms_per_scan"]
)


def score(traj: np.ndarray, gt: np.ndarray, elapsed_s: float) -> dict:
    i, j = ate.associate(traj[:, 0], gt[:, 0])
    if len(i) < 2:
        raise RuntimeError(f"only {len(i)} of {len(traj)} estimates match a ground-truth stamp")
    e, g = traj[i], gt[j]
    rt, rr = ate.rpe_pose(e[:, 1:8], g[:, 1:8], 100.0)
    return {
        "ate_unaligned": ate.ate_rmse(e[:, 1:4], g[:, 1:4], align=False),
        "ate_aligned": ate.ate_rmse(e[:, 1:4], g[:, 1:4], align=True),
        "rpe_trans_pct": rt,
        "rpe_rot_deg_per_100m": rr,
        "drift_per_km": ate.drift_per_km(e[:, 1:4], g[:, 1:4]),
        "ms_per_scan": elapsed_s / len(traj) * 1000,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--method", choices=sorted(METHODS), required=True)
    ap.add_argument("--bag", type=Path, required=True)
    ap.add_argument("--gt", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    m = {**_NULLS, "status": "ok", "failure_reason": None}
    log = [f"method={a.method} bag={a.bag} gt={a.gt}"]
    try:
        gt = read_tum(a.gt)
        t0 = time.perf_counter()
        traj = np.asarray(METHODS[a.method](a.bag, gt), float)
        elapsed = time.perf_counter() - t0
        elapsed = EXTRA.pop("cpu_s", elapsed)
        np.savetxt(a.out / "traj.tum", traj, fmt="%.9f")
        m.update(score(traj, gt, elapsed))
        if EXTRA:
            (a.out / "extra.json").write_text(json.dumps(EXTRA, indent=2))
    except Exception as ex:  # noqa: BLE001 - a failed method is data, not a crash
        m.update(status="failed", failure_reason=f"{type(ex).__name__}: {ex}" if not str(ex) else str(ex))
        log.append(traceback.format_exc())
    log.append(f"status={m['status']}")
    (a.out / "metrics.json").write_text(json.dumps(m, indent=2))
    (a.out / "log.txt").write_text("\n".join(log) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
