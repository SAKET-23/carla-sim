"""Run one SLAM method on a bag and score it against a TUM ground truth (X4 A4).

Writes <out>/traj.tum, metrics.json and log.txt. A failing method records status "failed" and its reason; exit code stays 0.
A method is `fn(bag: Path, gt: (N, 8) TUM array) -> (M, 8) TUM trajectory`. External programs run via infra/slam/run_<method>.sh
(`bash run_<method>.sh BAG OUT_DIR`, must leave OUT_DIR/traj.tum); only kiss_icp, kiss_slam and own_graph import their package.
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
CLOUD_TOPIC = "/lidar/points"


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
        return read_tum(out / "traj.tum")

    return run


def _kiss_icp(bag: Path, gt: np.ndarray) -> np.ndarray:
    """KISS-ICP on PointCloud2 messages of CLOUD_TOPIC (API per kiss-icp 1.x; first exercised in A5)."""
    from kiss_icp.config import KISSConfig
    from kiss_icp.kiss_icp import KissICP
    from rosbags.highlevel import AnyReader
    from scipy.spatial.transform import Rotation

    odom, rows = KissICP(KISSConfig()), []
    with AnyReader([Path(bag)]) as r:
        for con, t_ns, raw in r.messages(connections=[c for c in r.connections if c.topic == CLOUD_TOPIC]):
            m = r.deserialize(raw, con.msgtype)
            pts = np.frombuffer(m.data, "<f4").reshape(-1, m.point_step // 4)[:, :3].astype(np.float64)
            odom.register_frame(pts, np.zeros(len(pts)))
            P = odom.last_pose
            rows.append([t_ns / 1e9, *P[:3, 3], *Rotation.from_matrix(P[:3, :3]).as_quat()])
    return np.array(rows)


def _not_yet(name: str, task: str):
    def run(bag, gt):
        raise RuntimeError(f"{name} is implemented in {task}")

    return run


METHODS = {
    "kiss_icp": _kiss_icp,
    "kiss_slam": _not_yet("kiss_slam", "A5"),
    "own_graph": _not_yet("own_graph", "A10/A16"),
    **{m: _external(m) for m in
       ["genz_icp", "fast_lio2", "genz_lio", "lio_sam", "rtabmap_stereo", "rtabmap_rgbd", "rtabmap_lidar"]},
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
        np.savetxt(a.out / "traj.tum", traj, fmt="%.9f")
        m.update(score(traj, gt, elapsed))
    except Exception as ex:  # noqa: BLE001 - a failed method is data, not a crash
        m.update(status="failed", failure_reason=f"{type(ex).__name__}: {ex}" if not str(ex) else str(ex))
        log.append(traceback.format_exc())
    log.append(f"status={m['status']}")
    (a.out / "metrics.json").write_text(json.dumps(m, indent=2))
    (a.out / "log.txt").write_text("\n".join(log) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
