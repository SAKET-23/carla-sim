"""gnss_denied.py --run <npz|bag> --span-m {100,300,1000} --variant {odom,imu,map,visual} --out JSON

Runs FusionGraph with a GNSS dropout over `span-m` metres of arc length and writes the error at the end
of the dropout and the maximum error inside it. FusionGraph and synthetic_nav are imported
lazily (the slam extra); without gtsam only feed_gnss and span_errors are usable.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from hybrid_av.localization.gnss import dropout_mask


def feed_gnss(graph, t: np.ndarray, xyz: np.ndarray, present: np.ndarray) -> None:
    """Add a GNSS factor only where the sensor is present; no factor at all while it is absent."""
    for ti, p, ok in zip(t, xyz, present):
        if ok:
            graph.add_gnss(float(ti), p)


def span_errors(est_xy: np.ndarray, gt_xy: np.ndarray, arc: np.ndarray, span: tuple[float, float]) -> dict:
    """Position error at the last sample inside the span and the maximum inside it."""
    inside = ~dropout_mask(arc, [span])
    err = np.linalg.norm(np.asarray(est_xy)[inside] - np.asarray(gt_xy)[inside], axis=1)
    return {"end_error_m": float(err[-1]), "max_error_m": float(err.max())}


def run_variants(run, span: tuple[float, float]) -> dict:
    """FusionGraph (IMU + wheel + odometry) over a run with GNSS dropped over `span` (arc length, m).

    `imu` is the graph's own estimate; `odom` dead-reckons the odometry from the last estimate before the span;
    `map` is the online fixed-lag graph with a map-pose prior at 2 Hz (ground truth + 0.05 m, 0.002 rad: a
    successful scan-to-map match, synthetic) in place of GNSS.
    """
    from scipy.spatial.transform import Rotation

    from hybrid_av.eval.synthetic_nav import run_graph
    from hybrid_av.localization.graph import FusionGraph, GraphConfig

    cfg = GraphConfig(imu_accel_sigma=0.01, imu_gyro_sigma=0.0005, imu_bias_walk=1e-5)
    est = run_graph(FusionGraph(cfg, None), run)
    est_xy = np.array([[e.x, e.y] for e in est])
    gt = run.gt_xyz[:, :2]
    inside = np.flatnonzero(~dropout_mask(run.arc, [span]))
    i = inside[0] - 1
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = Rotation.from_euler("z", est[i].psi).as_matrix(), [est_xy[i, 0], est_xy[i, 1], 0.0]
    odo_xy = est_xy.copy()
    for k in inside:
        T = T @ run.odom[k]
        odo_xy[k] = T[:2, 3]
    g, m_est = FusionGraph(cfg, 5.0), []
    rng = np.random.default_rng(0)
    cov = np.diag([0.002**2] * 3 + [0.05**2] * 3)
    for k, t in enumerate(run.t):
        t = float(t)
        g.add_imu(t, run.imu_accel[k], run.imu_gyro[k])
        g.add_odometry(t, run.odom[k])
        g.add_wheel(t, float(run.wheel_v[k]))
        if k % 10 == 0:
            T = np.eye(4)
            T[:3, :3] = Rotation.from_euler("z", run.gt_psi[k]).as_matrix()
            T[:3, 3] = run.gt_xyz[k] + rng.normal(0, 0.05, 3)
            g.add_map_pose(t, T, cov)
        e = g.estimate(t)[0]
        m_est.append([e.x, e.y])
    return {
        "imu": span_errors(est_xy, gt, run.arc, span),
        "odom": span_errors(odo_xy, gt, run.arc, span),
        "map": span_errors(np.array(m_est), gt, run.arc, span),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--run", required=True, help="'synthetic' (2 km, 1 %% odometry scale error); npz/bag need A19"
    )
    ap.add_argument(
        "--span-m", type=float, choices=(100, 300, 1000), help="omit to write the table of all spans"
    )
    ap.add_argument("--variant", choices=("odom", "imu", "map", "visual"))
    ap.add_argument("--out", default="results/slam/gnss_denied/run.json")
    args = ap.parse_args()
    if args.run != "synthetic" or args.variant == "visual":
        raise SystemExit("only --run synthetic and variants odom/imu/map exist so far (bags need A19)")
    from hybrid_av.eval.synthetic_nav import make_run

    s = np.linspace(0, 2000, 201)
    path = np.stack([s, 20 * np.sin(s / 300)], 1)
    table = {}
    for span_m in (args.span_m,) if args.span_m else (100, 300, 1000):
        span = (500.0, 500.0 + span_m)
        run = make_run(path, np.full(len(s), 20.0), seed=7, scale_bias=0.01, dropouts=[span])
        for variant, r in run_variants(run, span).items():
            if args.variant in (None, variant):
                table[f"{variant}_{int(span_m)}m"] = r
    out = {"data": "synthetic: tests the technique, not our rig", "rows": table}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2))
    print(json.dumps(table, indent=1))


if __name__ == "__main__":
    main()
