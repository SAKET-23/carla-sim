import importlib.util
import json
from pathlib import Path

from rosbags.rosbag2 import Writer
from rosbags.typesys import Stores, get_types_from_msg, get_typestore

from hybrid_av.eval.latency import HealthRow, latency_table

_SPEC = importlib.util.spec_from_file_location(
    "latency_report", Path(__file__).resolve().parents[2] / "scripts/latency_report.py"
)
lr = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(lr)

CHAIN = ["carla_bridge", "detection_node", "mpc_node"]


def make_bag(path):
    ts = get_typestore(Stores.ROS2_HUMBLE)
    ts.register(get_types_from_msg(lr.MSG.read_text(), "hybrid_av_msgs/msg/NodeHealth"))
    T = ts.types["hybrid_av_msgs/msg/NodeHealth"]
    H, Time = ts.types["std_msgs/msg/Header"], ts.types["builtin_interfaces/msg/Time"]
    rows = []
    with Writer(path, version=9) as w:
        conn = w.add_connection(lr.TOPIC, T.__msgtype__, typestore=ts)
        for k in range(200):
            node = CHAIN[k % 3]
            stamp, recv = (k // 3) * 50_000_000, (k // 3) * 50_000_000 + (k % 3) * 5_000_000
            period, comp = 50.0 + k % 4, 1.0 + k % 7
            m = T(H(Time(stamp // 10**9, stamp % 10**9), "map"), node, period, comp, k // 30)
            w.write(conn, recv, ts.serialize_cdr(m, T.__msgtype__))
            rows.append(HealthRow(node, stamp, recv, period, comp, k // 30))
    return rows


def test_synthetic_bag_roundtrip(tmp_path):
    rows = make_bag(tmp_path / "bag")
    out = tmp_path / "t.json"
    lr.main(["--bag", str(tmp_path / "bag"), "--chain", ",".join(CHAIN), "--out", str(out)])
    want = latency_table(rows, CHAIN, lr.BUDGETS)
    assert json.loads(out.read_text()) == json.loads(json.dumps(want))


def test_cli_markdown_has_section7_columns(tmp_path):
    make_bag(tmp_path / "bag")
    md = tmp_path / "t.md"
    lr.main(
        [
            "--bag",
            str(tmp_path / "bag"),
            "--chain",
            ",".join(CHAIN),
            "--out",
            str(tmp_path / "t.json"),
            "--md",
            str(md),
        ]
    )
    assert md.read_text().splitlines()[0] == "| stage | budget ms | measured p50 ms | p99 ms | rate Hz |"
