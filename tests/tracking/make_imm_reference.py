"""Records / replays the IMM tracker on a fixed synthetic seed so speed work cannot change results.
Run only on code whose results are accepted: `uv run python -m tests.tracking.make_imm_reference`."""

import math
from pathlib import Path

import numpy as np

from hybrid_av.eval.synthetic_targets import FRONT, make_scenario
from hybrid_av.perception.base import Box3D
from hybrid_av.tracking.tracker import Tracker, TrackerConfig
from hybrid_av.types import EgoState, ObjectClass

PATH = Path(__file__).parent / "fixtures" / "imm_reference.npz"


def _scenes():
    """(ego, boxes, radar) per scan: dropout, occlusion, clutter, radar, a pedestrian and a reversed car."""
    for kind, seed, kw in (
        ("crossing", 3, {"clutter_rate": 0.5}),
        ("crossing", 5, {"dropout": 0.15}),
        ("occlusion", 1, {}),
        ("clutter", 2, {"clutter_rate": 1.0}),
        ("straight_turn_brake", 0, {}),
    ):
        sc = make_scenario(kind, seed, **kw)
        yield sc.ego, sc.boxes, sc.radar
    ego = [EgoState(k * 0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0) for k in range(100)]
    boxes = [
        [
            Box3D(
                10 + 1.2 * 0.05 * k, 3 + 0.5 * 0.05 * k, 0.9, 0.6, 0.6, 1.8, 0.0, ObjectClass.PEDESTRIAN, 1.0
            ),
            Box3D(
                60 - 10 * 0.05 * k, -4.0, 0.8, 4.5, 1.8, 1.6, math.pi, ObjectClass.CAR, 1.0
            ),  # reversed yaw
        ]
        for k in range(100)
    ]
    yield ego, boxes, [()] * 100


def replay() -> np.ndarray:
    """Rows (scene, scan, id, x, y, vx, vy, x7, mu3, diag P7; NaN for non-IMM) of every track every 5th scan."""
    rows = []
    for n, (ego, boxes, radar) in enumerate(_scenes()):
        tr = Tracker(TrackerConfig(filter="imm"), [FRONT])
        for k, e in enumerate(ego):
            tr.predict(e.t)
            tr.update_boxes(e.t, boxes[k], e)
            tr.update_radar(e.t, radar[k], e)
            if k % 5 == 0:
                for d in tr.track_details(confirmed_only=False):
                    o = d.obj
                    rows.append((n, k, o.id, o.x, o.y, o.vx, o.vy, *d.x, *d.mu, *np.diag(d.P)))
    w = max(map(len, rows))
    return np.array([(*r, *[np.nan] * (w - len(r))) for r in rows])


if __name__ == "__main__":
    PATH.parent.mkdir(exist_ok=True)
    np.savez(PATH, rows=replay())
