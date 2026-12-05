"""gnss_denied.py --run <npz|bag> --span-m {100,300,1000} --variant {odom,imu,map,visual} --out JSON

Runs FusionGraph with a GNSS dropout over `span-m` metres of arc length and writes the error at the end
of the dropout and the maximum error inside it. FusionGraph (X4 A10) and synthetic_nav are imported
lazily; without them only feed_gnss and span_errors are usable.
"""

import argparse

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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--span-m", type=float, choices=(100, 300, 1000), required=True)
    ap.add_argument("--variant", choices=("odom", "imu", "map", "visual"), required=True)
    ap.add_argument("--out", default="results/slam/gnss_denied/run.json")
    ap.parse_args()
    try:
        from hybrid_av.eval.synthetic_nav import make_run  # noqa: F401
        from hybrid_av.localization.graph import FusionGraph  # noqa: F401
    except ImportError as e:
        raise SystemExit(f"needs FusionGraph and synthetic_nav (X4 A10/A11, not merged here): {e}")
    raise SystemExit("FusionGraph wiring lands with A10; feed_gnss and span_errors are the reusable parts")


if __name__ == "__main__":
    main()
