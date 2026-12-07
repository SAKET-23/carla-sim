import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from hybrid_av.viz.evidence.pack import Pack
from hybrid_av.viz.evidence.render import render_frame

S = Path(__file__).resolve().parents[2] / "scripts"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, S / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


N, DT = 30, 0.05


def make_bag(path: Path, with_supervisor=True, second_source=False, shuffle=False):
    from rosbags.rosbag2 import StoragePlugin, Writer

    b, d = _load("bag_to_evidence"), _load("detect_bag")
    ts = b.typestore()
    conns = {}

    def put(w, topic, t, msg, lat=0.0):
        mt = b.TOPICS[topic]
        if topic not in conns:
            conns[topic] = w.add_connection(topic, mt, typestore=ts)
        w.write(conns[topic], int((t + lat) * 1e9) + 10**12, ts.serialize_cdr(msg, mt))

    def hdr(msg, t):
        msg.header.stamp.sec, msg.header.stamp.nanosec = int(t), round((t % 1) * 1e9)
        return msg

    with Writer(path, version=9, storage_plugin=StoragePlugin.MCAP) as w:
        route = d.blank(ts, "hybrid_av_msgs/msg/RouteInfo")
        route.x, route.y = np.linspace(0, 100, 101).astype(np.float32), np.zeros(101, np.float32)
        route.speed_limit, route.lane_width = np.full(101, 13.9, np.float32), np.full(101, 3.5, np.float32)
        put(w, "/carla/ego/route", 0.0, route)
        for k in range(N):
            t = k * DT
            c = d.blank(ts, "rosgraph_msgs/msg/Clock")
            c.clock.sec, c.clock.nanosec = int(t), round((t % 1) * 1e9)
            put(w, "/clock", t, c)
            od = hdr(d.blank(ts, "nav_msgs/msg/Odometry"), t)
            od.pose.pose.position.x, od.pose.pose.position.y, od.pose.pose.orientation.w = (
                1.5 * k * DT * 10,
                0.4,
                1.0,
            )
            od.twist.twist.linear.x = 15.0
            put(w, b.ODOM, t, od)
            if (
                second_source
            ):  # another stack on the same DDS domain publishing the same stamps from elsewhere
                od2 = hdr(d.blank(ts, "nav_msgs/msg/Odometry"), t)
                od2.pose.pose.position.x, od2.pose.pose.orientation.w = 500.0 + k, 1.0
                put(w, b.ODOM, t, od2, 0.003)
            ta = hdr(d.blank(ts, "hybrid_av_msgs/msg/TrackArray"), t)
            tr = d.blank(ts, "hybrid_av_msgs/msg/Track")
            tr.id, tr.cls, tr.position.x, tr.position.y = 7, 1, 30.0 + 10 * k * DT, 1.0
            tr.size.x, tr.size.y, tr.size.z = 4.5, 1.9, 1.5
            ta.tracks = [tr]
            put(w, b.OBJECTS, t, ta, 0.001)
            cmd = hdr(d.blank(ts, "hybrid_av_msgs/msg/VehicleCommand"), t)
            cmd.steer, cmd.throttle = 0.1, 0.3
            put(w, "/carla/ego/command", t, cmd, 0.004)
            dg = hdr(d.blank(ts, "hybrid_av_msgs/msg/MpcDiagnostics"), t)
            dg.solve_time_ms, dg.status = 3.0 + k % 3, "solved"
            put(w, "/autonomy/mpc_diagnostics", t, dg, 0.004)
            ref = hdr(d.blank(ts, "hybrid_av_msgs/msg/ReferenceTrajectory"), t)
            ref.x, ref.y = (
                np.linspace(0, 20, 21).astype(np.float32) + 1.5 * k * DT * 10,
                np.zeros(21, np.float32),
            )
            ref.psi, ref.v = np.zeros(21, np.float32), np.zeros(21, np.float32)
            put(w, "/autonomy/reference", t, ref, 0.003)
            if with_supervisor:
                sup = hdr(d.blank(ts, "hybrid_av_msgs/msg/SupervisorState"), t)
                sup.state = "NOMINAL" if k < 20 else "MRM"
                put(w, "/safety/supervisor", t, sup, 0.002)
                aeb = d.blank(ts, "std_msgs/msg/Bool")
                aeb.data = k >= 25
                put(w, "/safety/aeb", t, aeb, 0.003)
                rep = hdr(d.blank(ts, "hybrid_av_msgs/msg/NodeHealth"), t)
                rep.node, rep.period_ms, rep.compute_ms = "mpc_node", 50.0, 3.0
                put(w, "/safety/health", t, rep, 0.003)
                row = hdr(d.blank(ts, "hybrid_av_msgs/msg/NodeHealth"), t)
                if k % 2:
                    continue  # no watchdog row on odd ticks: the state carries forward
                row.node, row.period_ms = "mpc_node:OK" if k < 20 else "mpc_node:DEAD", float("nan")
                put(w, "/safety/health", t, row, 0.004)
    return path


@pytest.fixture(scope="module")
def pack(tmp_path_factory):
    root = tmp_path_factory.mktemp("bag")
    make_bag(root / "bag")
    out = _load("bag_to_evidence").convert(root / "bag", root / "pack", {"scenario": "synthetic", "seed": 1})
    return Pack(out)


def test_bag_becomes_a_pack(pack):
    m = pack.manifest
    assert m["ticks"] == N and m["backend"] == "ros-litesim" and m["scenario"] == "synthetic"
    assert {"ego", "actors", "mpc", "supervisor", "watchdog"} <= set(m["streams"])
    assert "lidar" in m["missing"] and "cameras" in m["missing"]
    e = pack.get("ego", 4)
    assert np.isclose(e[0], 1.5 * 4 * 0.5) and np.isclose(pack.at("speed", 4), 15.0)
    a = pack.get("actors", 4)  # world (30+2, 1.0) minus ego (3, 0.4) -> ego frame
    assert a.shape == (1, 11) and a[0, 0] == 7 and a[0, 1] == 0 and np.isclose(a[0, 2], 30.0 + 2.0 - 3.0)
    assert pack.get("mpc", 4).shape == (21, 2) and np.isclose(pack.at("solve_ms", 4), 3.0 + 4 % 3)
    assert np.isclose(pack.at("cross_track", 4), -0.4) or np.isclose(pack.at("cross_track", 4), 0.4)
    assert (
        pack.get("supervisor", 3)[0] == 0
        and pack.get("supervisor", 22)[0] == 3
        and pack.get("supervisor", 27)[1] == 1
    )
    assert pack.get("watchdog", 3)[0, 3] == 0 and pack.get("watchdog", 23)[0, 3] == 2
    assert pack.manifest["watchdog_nodes"] == ["mpc_node"] and np.isclose(pack.get("watchdog", 3)[0, 2], 0.05)
    assert pack.static("route_xy").shape == (101, 2)


def test_timing_in_manifest(pack):
    tm = pack.manifest["ros_timing"]
    assert tm[_load("bag_to_evidence").ODOM]["n"] == N and np.isclose(
        tm["/autonomy/mpc_diagnostics"]["latency_ms_p50"], 4.0, atol=0.1
    )
    assert (
        np.isclose(tm["/autonomy/mpc_diagnostics"]["expected_hz"], 20.0)
        and tm["/carla/ego/route"]["expected_hz"] is None
    )
    assert tm["/autonomy/mpc_diagnostics"]["stamp_skew_ms"] < 1e-3
    assert pack.static("timing:/autonomy/reference").shape == (N, 2)
    assert "latency_ms_p50" not in tm["/carla/ego/route"]


def test_without_supervisor_topics_stream_is_absent(tmp_path):
    make_bag(tmp_path / "bag", with_supervisor=False)
    p = Pack(_load("bag_to_evidence").convert(tmp_path / "bag", tmp_path / "pack"))
    assert "supervisor" in p.manifest["missing"] and "watchdog" in p.manifest["missing"]


@pytest.mark.parametrize("layout", ["L1", "L5", "L6", "L7"])
def test_pack_renders(pack, layout):
    img, texts = render_frame(pack, layout, 22)
    assert img.size == (1920, 1080)
    blob = " | ".join(t for _, t in texts)
    if layout == "L7":  # ROS graph health: per-topic rate, latency, sync, watchdog states
        assert "/autonomy/mpc_diagnostics" in blob and "20.0 / 20.0 Hz" in blob and "p50 4.0" in blob
        assert "mpc_node" in blob and "DEAD" in blob and "NOT RECORDED" not in blob


def test_cli_main(tmp_path):
    make_bag(tmp_path / "bag")
    _load("bag_to_evidence").main([str(tmp_path / "bag"), "--out", str(tmp_path / "p"), "--host", "docker"])
    assert json.loads((tmp_path / "p/manifest.json").read_text())["host"] == "docker"


def test_duplicate_publishers_are_deduped_and_reported(tmp_path):
    make_bag(tmp_path / "bag", second_source=True)
    p = Pack(_load("bag_to_evidence").convert(tmp_path / "bag", tmp_path / "pack"))
    assert p.manifest["ticks"] == N and p.manifest["duplicate_stamps"][_load("bag_to_evidence").ODOM] == N
    x = np.array([p.get("ego", k)[0] for k in range(N)])
    assert (x < 100).all() and (np.diff(x) > 0).all()  # first source only, no zig-zag
