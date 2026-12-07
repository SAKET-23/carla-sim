"""Records / replays the legacy (filter: cv) tracker on stored inputs. Run once on untouched code:
`uv run python -m tests.tracking.make_cv_reference`."""

from pathlib import Path

import numpy as np

from hybrid_av.eval.synthetic_targets import FRONT, make_scenario
from hybrid_av.perception.base import Box3D, RadarDetection
from hybrid_av.tracking.tracker import Tracker, TrackerConfig
from hybrid_av.types import EgoState, ObjectClass

PATH = Path(__file__).parent / "fixtures" / "cv_reference.npz"


def replay(d, radar_on: bool) -> np.ndarray:
    """Rows (scan, id, x, y, yaw, vx, vy) of every confirmed track after each scan."""
    tr = Tracker(TrackerConfig(), [FRONT])
    rows = []
    for k, e in enumerate(d["ego"]):
        ego = EgoState(*e)
        boxes = [
            Box3D(*b[1:7], b[7], ObjectClass(int(b[8])), b[9]) for b in d["boxes"][d["boxes"][:, 0] == k]
        ]
        radar = [RadarDetection(*r[1:5], "front") for r in d["radar"][d["radar"][:, 0] == k]]
        tr.predict(ego.t)
        tr.update_boxes(ego.t, boxes, ego)
        if radar_on:
            tr.update_radar(ego.t, radar, ego)
        rows += [(k, o.id, o.x, o.y, o.yaw, o.vx, o.vy) for o in tr.tracks()]
    return np.array(rows)


def record() -> None:
    sc = make_scenario("crossing", seed=3, clutter_rate=0.5)
    d = {
        "ego": np.array([(e.t, e.x, e.y, e.psi, e.vx, e.vy, e.r, e.ax) for e in sc.ego]),
        "boxes": np.array(
            [
                (k, b.x, b.y, b.z, b.length, b.width, b.height, b.yaw, int(b.cls), b.score)
                for k, bs in enumerate(sc.boxes)
                for b in bs
            ]
        ),
        "radar": np.array(
            [(k, r.depth, r.azimuth, r.altitude, r.velocity) for k, rs in enumerate(sc.radar) for r in rs]
        ),
    }
    np.savez(PATH, **d, cv_radar_off=replay(d, False), cv_radar_on=replay(d, True))


if __name__ == "__main__":
    record()
