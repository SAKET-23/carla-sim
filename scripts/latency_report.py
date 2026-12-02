"""Latency table (02-architecture.md section 7) from the NodeHealth messages on /safety/health in a rosbag2.

Reads the bag with `rosbags` (no ROS needed). Wall time is the bag receive time, so recorder queueing noise stays
in the numbers (stated in the markdown footer).
"""

import argparse
import json
from pathlib import Path

from hybrid_av.eval.latency import HealthRow, latency_table

TOPIC = "/safety/health"
MSG = Path(__file__).resolve().parents[1] / "ros2_ws/src/hybrid_av_msgs/msg/NodeHealth.msg"
# 02-architecture.md section 7, per node
BUDGETS = {"carla_bridge": 5.0, "segmentation_node": 8.0, "detection_node": 15.0, "tracker_node": 3.0,
           "mpc_node": 10.0}  # fmt: skip


def read_rows(bag: Path) -> list[HealthRow]:
    from rosbags.rosbag2 import Reader
    from rosbags.typesys import Stores, get_types_from_msg, get_typestore

    ts = get_typestore(Stores.ROS2_HUMBLE)
    ts.register(get_types_from_msg(MSG.read_text(), "hybrid_av_msgs/msg/NodeHealth"))
    rows = []
    with Reader(bag) as rd:
        for conn, t_ns, raw in rd.messages(connections=[c for c in rd.connections if c.topic == TOPIC]):
            m = ts.deserialize_cdr(raw, conn.msgtype)
            stamp = m.header.stamp.sec * 10**9 + m.header.stamp.nanosec
            rows.append(
                HealthRow(
                    m.node, stamp, t_ns, float(m.period_ms), float(m.compute_ms), int(m.deadline_misses)
                )
            )
    return rows


def _f(x, spec=".2f") -> str:
    return "-" if x is None else format(x, spec)


def markdown(t: dict) -> str:
    out = ["| stage | budget ms | measured p50 ms | p99 ms | rate Hz |", "|---|---|---|---|---|"]
    for name, n in t["nodes"].items():
        out.append(f"| {name} | {_f(n['budget_ms'], '.1f')} | {_f(n['compute_p50_ms'])} | "
                   f"{_f(n['compute_p99_ms'])} | {_f(n['rate_hz'], '.1f')} |")  # fmt: skip
    for name, s in t["stages"].items():
        out.append(
            f"| {name} (receive-time gap) | - | {_f(s['stage_p50_ms'])} | {_f(s['stage_p99_ms'])} | - |"
        )
    e = t["end_to_end"]
    out.append(f"| end to end (< 80 ms) | 80 | {_f(e.get('p50_ms'))} | {_f(e.get('p99_ms'))} | - |")
    out.append("\nTimes are bag receive times: recorder and DDS queueing noise is included.")
    return "\n".join(out) + "\n"


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bag", type=Path, required=True)
    ap.add_argument("--chain", required=True, help="comma-separated node names, source first")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--md", type=Path)
    a = ap.parse_args(argv)
    t = latency_table(read_rows(a.bag), a.chain.split(","), BUDGETS)
    a.out.write_text(json.dumps(t, indent=2))
    if a.md:
        a.md.write_text(markdown(t))
    return t


if __name__ == "__main__":
    main()
