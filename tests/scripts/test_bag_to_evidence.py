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


def _bag_from_pack(pack: Pack, path: Path, final=None) -> Path:
    """Write the ROS-topic view of a LiteSim evidence pack (world frame, as litesim_node publishes it)."""
    from rosbags.rosbag2 import StoragePlugin, Writer

    b, d = _load("bag_to_evidence"), _load("detect_bag")
    ts, conns = b.typestore(), {}
    cls_back = {0: 1, 1: 2, 2: 4, 3: 3}  # pack class index -> ObjectClass

    def put(w, topic, t, msg):
        if topic not in conns:
            conns[topic] = w.add_connection(topic, b.TOPICS[topic], typestore=ts)
        w.write(conns[topic], int(t * 1e9) + 10**12, ts.serialize_cdr(msg, b.TOPICS[topic]))

    def hdr(msg, t):
        msg.header.stamp.sec, msg.header.stamp.nanosec = int(t), round((t % 1) * 1e9)
        return msg

    route = pack.static("route_xy")
    with Writer(path, version=9, storage_plugin=StoragePlugin.MCAP) as w:
        r = d.blank(ts, "hybrid_av_msgs/msg/RouteInfo")
        r.x, r.y = route[:, 0].astype(np.float32), route[:, 1].astype(np.float32)
        r.speed_limit, r.lane_width = (
            np.full(len(route), 13.9, np.float32),
            np.full(len(route), 3.5, np.float32),
        )
        put(w, b.ROUTE, 0.0, r)
        rows = [
            (
                fr["tick"],
                fr["sim_time"],
                pack.get("ego", fr["tick"])[[0, 1, 3, 4, 5]],
                pack.get("actors", fr["tick"]),
            )
            for fr in pack.frames
        ]
        if final is not None:  # the post-step observation of the last step (the contact pose)
            rows.append((len(rows), *final))
        for k, t, (x, y, psi, vx, vy), acts in rows:
            od = hdr(d.blank(ts, "nav_msgs/msg/Odometry"), t)
            od.pose.pose.position.x, od.pose.pose.position.y = x, y
            od.pose.pose.orientation.z, od.pose.pose.orientation.w = np.sin(psi / 2), np.cos(psi / 2)
            od.twist.twist.linear.x, od.twist.twist.linear.y = vx, vy
            put(w, b.ODOM, t, od)
            ta, c, s = hdr(d.blank(ts, "hybrid_av_msgs/msg/TrackArray"), t), np.cos(psi), np.sin(psi)
            ta.tracks = []
            for a in acts:
                tr = d.blank(ts, "hybrid_av_msgs/msg/Track")
                tr.id, tr.cls = int(a[0]), cls_back[int(a[1])]
                tr.position.x, tr.position.y = x + c * a[2] - s * a[3], y + s * a[2] + c * a[3]
                tr.yaw, tr.size.x, tr.size.y, tr.size.z = a[8] + psi, a[5], a[6], a[7]
                tr.velocity.x, tr.velocity.y = c * a[9] - s * a[10], s * a[9] + c * a[10]
                ta.tracks.append(tr)
            put(w, b.OBJECTS, t, ta)
    return path


def test_bag_numbers_agree_with_the_litesim_pack_of_the_same_scenario(tmp_path, monkeypatch):
    """Same scenario and seed: the pack built from the bag topics matches the in-process LiteSim evidence pack."""
    import sys

    sys.path.insert(0, str(S))
    rs = _load("run_scenario")
    ev = tmp_path / "ev"
    argv = [
        "run_scenario.py",
        "--family",
        "lead_hard_brake",
        "--seed",
        "50000",
        "--ticks",
        "400",
        "--record-every",
        "1",
    ]
    monkeypatch.setattr(sys, "argv", [*argv, "--evidence", str(ev), "--out", str(tmp_path / "runs")])
    rs.main()
    a = Pack(ev)
    tr = np.load(next((tmp_path / "runs").glob("*/trace.npz")))
    t_f, x_f, y_f, psi_f = tr["final_pose"]
    c, s = np.cos(psi_f), np.sin(psi_f)
    ids = sorted(int(k[3:-2]) for k in tr if k.startswith("act") and k.endswith("_x"))
    acts = np.array([[i, 0, c * (xy[0] - x_f) + s * (xy[1] - y_f), -s * (xy[0] - x_f) + c * (xy[1] - y_f), 0.8, lw[0], lw[1], 1.5, yaw - psi_f, 0, 0]
                     for i, xy, yaw, lw in zip(ids, tr["final_actors_xy"], tr["final_actors_yaw"], tr["final_actors_lw"], strict=True) if np.isfinite(xy[0])])  # fmt: skip
    bag = _bag_from_pack(a, tmp_path / "bag", final=(t_f, (x_f, y_f, psi_f, 0.0, 0.0), acts))
    p = Pack(_load("bag_to_evidence").convert(bag, tmp_path / "pack"))
    n = a.manifest["ticks"]
    assert p.manifest["ticks"] == n + 1
    p = _Head(p, n)
    assert np.allclose(p.metric("speed"), a.metric("speed"), atol=1e-6)
    assert np.nanmax(np.abs(p.metric("cross_track") - a.metric("cross_track"))) < 0.15
    assert np.abs(np.abs(p.metric("cross_track")).max() - np.abs(a.metric("cross_track")).max()) < 0.15
    both = np.isfinite(a.metric("nearest_obj_m"))
    assert (np.isfinite(p.metric("nearest_obj_m")) == both).all()
    assert np.allclose(p.metric("nearest_obj_m")[both], a.metric("nearest_obj_m")[both], atol=0.05)
    assert np.allclose(p.metric("ttc_closing"), a.metric("ttc_closing"), atol=0.05)
    assert abs(p.metric("route_completion")[-1] - a.metric("route_completion")[-1]) < 0.02
    coll = lambda q: np.flatnonzero(np.isin(q.metric("infraction"), (1, 2, 3)))
    assert list(coll(p)) == list(coll(a))
    assert abs(p.metric("driving_score")[-1] - a.metric("driving_score")[-1]) < 2.0
    assert np.nanmax(np.abs(p.metric("cross_track"))) < 10  # no -86 m reading


class _Head:
    """The first n ticks of a pack (the bag has one extra, the contact pose)."""

    def __init__(self, pack, n):
        self.pack, self.n = pack, n

    def metric(self, name):
        return self.pack.metric(name)[: self.n]
