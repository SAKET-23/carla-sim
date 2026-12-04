"""Records / replays the IMM tracker on a fixed synthetic seed so speed work cannot change results.
Run only on code whose results are accepted: `uv run python -m tests.tracking.make_imm_reference`."""

from pathlib import Path

import numpy as np

from hybrid_av.eval.synthetic_targets import FRONT, make_scenario
from hybrid_av.tracking.tracker import Tracker, TrackerConfig

PATH = Path(__file__).parent / "fixtures" / "imm_reference.npz"


def replay() -> np.ndarray:
    """Rows (scan, id, x[7], mu[3], diag P[7]) of every track after each 5th scan, boxes and radar."""
    sc = make_scenario("crossing", seed=3, clutter_rate=0.5)
    tr = Tracker(TrackerConfig(filter="imm"), [FRONT])
    rows = []
    for k, t in enumerate(sc.t):
        tr.predict(t)
        tr.update_boxes(t, sc.boxes[k], sc.ego[k])
        tr.update_radar(t, sc.radar[k], sc.ego[k])
        if k % 5 == 0:
            rows += [
                (k, d.obj.id, *d.x, *d.mu, *np.diag(d.P)) for d in tr.track_details(confirmed_only=False)
            ]
    return np.array(rows)


if __name__ == "__main__":
    PATH.parent.mkdir(exist_ok=True)
    np.savez(PATH, rows=replay())
