"""E-10: replay a recorded bag through the sensor checks with frames repeated or GNSS muted (X7 A8).

Prints the detection delay of the injected fault and the number of false positives before it. Needs an X0 task 9 bag
(rig v1 or slam_capture); POD-DEFERRED until such a bag exists: without --bag DIR it exits with that message and
nothing has been measured. Reads with `rosbags` (no ROS needed).
"""

import argparse
import sys
from pathlib import Path

import numpy as np

from hybrid_av.safety.sensor_checks import FrozenDetector, StaleDetector, image_hash

IMAGE, GNSS = "/carla/ego/camera/front/image", "/carla/ego/gnss"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bag", type=Path)
    ap.add_argument("--image-topic", default=IMAGE)
    ap.add_argument("--gnss-topic", default=GNSS)
    ap.add_argument("--speed", type=float, default=5.0, help="ego speed (m/s) assumed for the frozen gate")
    ap.add_argument(
        "--freeze-after", type=float, help="seconds from bag start: repeat the last image from here"
    )
    ap.add_argument("--mute-gnss-after", type=float, help="seconds from bag start: drop GNSS fixes from here")
    a = ap.parse_args()
    if a.bag is None or not a.bag.exists():
        print("E-10 is pod-deferred: no X0 task 9 bag given or found; nothing measured.", file=sys.stderr)
        return 2
    from rosbags.rosbag2 import Reader
    from rosbags.typesys import Stores, get_typestore

    ts, frozen, fl, last, t0 = get_typestore(Stores.ROS2_HUMBLE), FrozenDetector(), None, None, None
    stale, tick_dt, gnss_seen = None, None, []
    hits = {"frozen": None, "stale": None}
    false_pos = {"frozen": 0, "stale": 0}
    with Reader(a.bag) as rd:
        conns = [c for c in rd.connections if c.topic in (a.image_topic, a.gnss_topic)]
        for conn, t_ns, raw in rd.messages(connections=conns):
            t0 = t_ns if t0 is None else t0
            t = (t_ns - t0) * 1e-9
            if conn.topic == a.gnss_topic:
                gnss_seen.append(t)
                if (
                    len(gnss_seen) == 2
                ):  # period from the first two fixes: the detector counts in these periods
                    tick_dt = gnss_seen[1] - gnss_seen[0]
                    stale = StaleDetector({"gnss": 1})
                continue
            m = ts.deserialize_cdr(raw, conn.msgtype)
            img = np.frombuffer(m.data, np.uint8).reshape(m.height, m.step)
            if a.freeze_after is not None and t >= a.freeze_after:
                img = last if last is not None else img
                fl = t if fl is None else fl
            else:
                last = img
            if frozen.update("cam", image_hash(img), a.speed):
                key = "frozen"
                if fl is not None:
                    hits[key] = hits[key] if hits[key] is not None else t - fl
                else:
                    false_pos[key] += 1
    if stale is not None and tick_dt:  # stale replay on the fix timestamps, silent gap after the mute time
        for k, t in enumerate(gnss_seen):
            arrived = {"gnss"} if a.mute_gnss_after is None or t < a.mute_gnss_after else set()
            if stale.update(k, arrived) and (a.mute_gnss_after is None or t < a.mute_gnss_after):
                false_pos["stale"] += 1
    print(f"frozen: delay {hits['frozen']} s, false positives {false_pos['frozen']}")
    print(
        f"gnss stale: false positives {false_pos['stale']} (delay: first fix gap beyond 4 periods = {4 * (tick_dt or 0):.2f} s)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
