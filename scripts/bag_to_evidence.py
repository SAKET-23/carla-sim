"""Convert a rosbag2 (mcap or sqlite3) of the hybrid_av stack topics into an evidence pack (evidence-recording.md 9b).

  bag_to_evidence.py BAG_DIR --out PACK [--scenario NAME --seed N --host NAME --result result.json]

Uses `rosbags` only (no ROS install). One tick per /carla/ego/ground_truth/odom message; header-stamped messages join the
tick with the same sim stamp (else the latest earlier one), /safety/aeb (no header) joins by the latest /clock at receipt.
Streams: ego, actors (TrackArray -> ego frame), mpc (/autonomy/reference xy), traj (/planning/local_trajectory),
supervisor (state, AEB), watchdog (one row per node). Per-topic timing goes to manifest["ros_timing"] (rate, latency
vs odometry, stamp skew) and raw/static.npz ("timing:<topic>": header stamp s, receive time s) for the L7 layout.
"""

import argparse
import json
import platform
from pathlib import Path

import numpy as np
from rosbags.rosbag2 import Reader
from rosbags.typesys import Stores, get_types_from_msg, get_typestore

from hybrid_av.geometry import obb_overlap
from hybrid_av.sim.litesim.rules import ego_box_offset
from hybrid_av.vehicle.params import VehicleParams
from hybrid_av.viz.evidence.pack import EGO_COLS, PackWriter
from hybrid_av.viz.evidence.record import git_info

ROOT = Path(__file__).resolve().parents[1]
ODOM, OBJECTS, ROUTE = "/carla/ego/ground_truth/odom", "/carla/ground_truth/objects", "/carla/ego/route"
TOPICS = {
    "/clock": "rosgraph_msgs/msg/Clock", ODOM: "nav_msgs/msg/Odometry",
    OBJECTS: "hybrid_av_msgs/msg/TrackArray", ROUTE: "hybrid_av_msgs/msg/RouteInfo",
    "/carla/ego/command": "hybrid_av_msgs/msg/VehicleCommand",
    "/autonomy/mpc_diagnostics": "hybrid_av_msgs/msg/MpcDiagnostics",
    "/autonomy/reference": "hybrid_av_msgs/msg/ReferenceTrajectory",
    "/planning/local_trajectory": "hybrid_av_msgs/msg/LocalTrajectory",
    "/safety/supervisor": "hybrid_av_msgs/msg/SupervisorState", "/safety/aeb": "std_msgs/msg/Bool",
    "/safety/health": "hybrid_av_msgs/msg/NodeHealth",
}  # fmt: skip
_CLS = {1: 0, 2: 1, 4: 2, 3: 3, 0: 0}  # ObjectClass (UNKNOWN CAR TRUCK PEDESTRIAN CYCLIST) -> CLASSES index
_SUP = {"NOMINAL": 0, "DEGRADED": 1, "TOR": 2, "MANUAL": 2, "MRM": 3, "MRM_IMMEDIATE": 3, "STOPPED": 3}
_WD = {"OK": 0, "DEGRADED": 1, "DEAD": 2, "stale": 1, "frozen": 2}
PARAMS = VehicleParams()  # the LiteSim ego the bag was recorded from
OFF = ego_box_offset(PARAMS)
DIAG_RANGE = 40.0
LATCHED = (ROUTE,)  # published once: no rate


def typestore():
    ts = get_typestore(Stores.ROS2_HUMBLE)
    types = {}
    for f in (ROOT / "ros2_ws/src/hybrid_av_msgs/msg").glob("*.msg"):
        types.update(get_types_from_msg(f.read_text(), f"hybrid_av_msgs/msg/{f.stem}"))
    ts.register(types)
    return ts


def _sec(stamp) -> float:
    return stamp.sec + stamp.nanosec * 1e-9


def _yaw(q) -> float:
    return float(np.arctan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))


def read(bag: Path, dups: dict | None = None) -> dict[str, list]:
    """topic -> [(recv_s, msg)] in header-stamp order, one message per stamp (the first received), only the TOPICS.
    Header-less topics (/clock, /safety/aeb) stay in bag order. `dups` collects how many duplicate stamps were dropped:
    that means two publishers on one topic (two stacks on one DDS domain), and the pack is not trustworthy."""
    ts, out = typestore(), {t: [] for t in TOPICS}
    with Reader(bag) as r:
        for conn, t_ns, raw in r.messages(connections=[c for c in r.connections if c.topic in TOPICS]):
            out[conn.topic].append((t_ns * 1e-9, ts.deserialize_cdr(raw, conn.msgtype)))
    for topic, lst in out.items():
        if lst and hasattr(lst[0][1], "header") and topic != ROUTE:
            seen, kept = set(), []
            for recv, m in sorted(lst, key=lambda x: (_sec(x[1].header.stamp), x[0])):
                key = (
                    _sec(m.header.stamp),
                    getattr(m, "node", None),
                )  # health rows share a stamp across nodes
                if key not in seen:
                    seen.add(key)
                    kept.append((recv, m))
            if dups is not None and len(lst) - len(kept) > 0 and topic != "/safety/health":
                dups[topic] = len(lst) - len(kept)
            out[topic] = kept
    return out


def _stamp(topic, msg, recv, clock_idx) -> float:
    """Sim stamp of a message: its header, /clock for Bool, the clock at receipt for header-less."""
    if hasattr(msg, "header"):
        return _sec(msg.header.stamp)
    i = np.searchsorted(clock_idx[0], recv, side="right") - 1
    return float(clock_idx[1][max(i, 0)])


def timing(msgs: dict[str, list], odom_recv: dict[float, float], dt: float) -> dict[str, dict]:
    """Per topic: n, hz over the run, expected hz (1/dt per tick topics), latency to the odometry of the same stamp, stamp skew."""
    stamps = np.array(sorted(odom_recv))
    out = {}
    for topic, lst in msgs.items():
        if not lst:
            continue
        recv = np.array([r for r, _ in lst])
        span = max(recv[-1] - recv[0], 1e-9) if len(lst) > 1 else 0.0
        st = np.array([_sec(m.header.stamp) if hasattr(m, "header") else np.nan for _, m in lst])
        row = {"n": len(lst), "hz": float((len(lst) - 1) / span) if span and topic not in LATCHED else None,
               "sim_hz": float((len(lst) - 1) / max(np.nanmax(st) - np.nanmin(st), 1e-9)) if np.isfinite(st).sum() > 1 else None,
               "expected_hz": None if topic in LATCHED or topic == "/safety/health" else 1.0 / dt}  # fmt: skip
        ok = np.isfinite(st) & (topic not in LATCHED)
        if ok.any():
            j = np.clip(np.searchsorted(stamps, st[ok], side="right") - 1, 0, len(stamps) - 1)
            exact = np.abs(stamps[j] - st[ok]) < 1e-6
            lat = (recv[ok][exact] - np.array([odom_recv[s] for s in stamps[j][exact]])) * 1e3
            row["latency_ms_p50"] = float(np.percentile(lat, 50)) if len(lat) else None
            row["latency_ms_p99"] = float(np.percentile(lat, 99)) if len(lat) else None
            row["stamp_skew_ms"] = float(np.mean(np.abs(stamps[j] - st[ok])) * 1e3)
        out[topic] = row
    return out


def convert(bag: Path, out: Path, meta: dict | None = None, result: dict | None = None) -> Path:
    dups: dict[str, int] = {}
    msgs = read(bag, dups)
    odoms = msgs[ODOM]
    if not odoms:
        raise SystemExit(f"{bag}: no {ODOM} messages")
    stamps = np.array([_sec(m.header.stamp) for _, m in odoms])
    dt = float(np.median(np.diff(stamps))) if len(stamps) > 1 else 0.05
    clock = (np.array([r for r, _ in msgs["/clock"]]), np.array([_sec(m.clock) for _, m in msgs["/clock"]]))
    tick_of = lambda s: int(np.clip(np.searchsorted(stamps, s + 1e-6, side="right") - 1, 0, len(stamps) - 1))
    by_tick: dict[str, dict[int, object]] = {t: {} for t in TOPICS}
    wd: dict[int, dict[str, int]] = {}
    hb: dict[str, tuple[float, float]] = {}  # node -> (last report sim s, period s), updated in stamp order
    wd_rows: dict[int, dict[str, tuple]] = {}
    nodes: list[str] = []
    for topic, lst in msgs.items():
        for recv, m in lst:
            if topic == ROUTE or topic == "/clock":
                continue
            k = tick_of(_stamp(topic, m, recv, clock))
            if topic == "/safety/health":
                if ":" in m.node:  # watchdog row "<node>:<STATE>"
                    n, s = m.node.rsplit(":", 1)
                    wd.setdefault(k, {})[n] = _WD.get(s, 1)
                    if n not in nodes:
                        nodes.append(n)
                else:  # a node's own report
                    hb[m.node] = (
                        _sec(m.header.stamp),
                        (m.period_ms * 1e-3) if np.isfinite(m.period_ms) else dt,
                    )
                    wd_rows.setdefault(k, {})[m.node] = hb[m.node]
            else:
                by_tick[topic][k] = m
    route = msgs[ROUTE][0][1] if msgs[ROUTE] else None
    route_xy = np.column_stack([route.x, route.y]).astype(float) if route is not None else None
    route_len = float(np.sum(np.hypot(*np.diff(route_xy, axis=0).T))) if route_xy is not None else None
    w = PackWriter(out, dt=dt, record_every=1)
    cols = {k: [] for k in ("vx", "cross_track", "heading_err", "steer", "throttle", "brake", "ax", "solve_ms", "mu_est",
                            "mu_true", "slack_f", "ttc_min", "route_s", "infraction", "obj_dx", "obj_dy", "vy", "obj_vx", "obj_vy")}  # fmt: skip
    last_hb: dict[str, tuple] = {}
    lim: list[float] = []
    cur_wd: dict[str, int] = {}
    for k, (recv, od) in enumerate(odoms):
        p, q, v = od.pose.pose.position, od.pose.pose.orientation, od.twist.twist.linear
        psi, cmd, diag = (
            _yaw(q),
            by_tick["/carla/ego/command"].get(k),
            by_tick["/autonomy/mpc_diagnostics"].get(k),
        )
        ego = dict.fromkeys(EGO_COLS, 0.0) | {"x": p.x, "y": p.y, "z": p.z, "psi": psi, "vx": v.x, "vy": v.y,
            "ax": diag.ax if diag else 0.0, "steer": cmd.steer if cmd else 0.0, "throttle": cmd.throttle if cmd else 0.0,
            "brake": cmd.brake if cmd else 0.0, "x_est": np.nan, "y_est": np.nan, "psi_est": np.nan}  # fmt: skip
        c, s = np.cos(psi), np.sin(psi)
        objs = by_tick[OBJECTS].get(k)
        rows = []
        for t in objs.tracks if objs is not None else []:
            dx, dy = t.position.x - p.x, t.position.y - p.y
            if np.hypot(dx, dy) <= 80.0:
                rows.append([t.id, _CLS.get(int(t.cls), 0), c * dx + s * dy, -s * dx + c * dy, t.position.z, t.size.x,
                             t.size.y, t.size.z, t.yaw - psi, c * t.velocity.x + s * t.velocity.y, -s * t.velocity.x + c * t.velocity.y])  # fmt: skip
        actors = np.array(rows, float).reshape(-1, 11)
        raw, outs = {"ego": np.array([ego[c_] for c_ in EGO_COLS])}, {}
        if objs is not None:
            raw["actors"] = actors
        for topic, name in (("/autonomy/reference", "mpc"), ("/planning/local_trajectory", "traj")):
            m = by_tick[topic].get(k)
            if m is not None and len(m.x):
                outs[name] = np.column_stack([m.x, m.y]).astype(float)
        sup, aeb = by_tick["/safety/supervisor"].get(k), by_tick["/safety/aeb"].get(k)
        if sup is not None or aeb is not None:
            outs["supervisor"] = np.array([_SUP.get(sup.state, 3) if sup else 0, float(aeb.data) if aeb else 0.0, sup.tor_remaining if sup else 0.0])  # fmt: skip
        cur_wd.update(wd.get(k, {}))  # a node keeps its last reported state until the watchdog says otherwise
        last_hb.update(wd_rows.get(k, {}))
        if cur_wd:
            nan2 = (np.nan, np.nan)
            outs["watchdog"] = np.array(
                [
                    [nodes.index(n), last_hb.get(n, nan2)[0], last_hb.get(n, nan2)[1], st]
                    for n, st in cur_wd.items()
                ]
            )
        w.add(k, float(stamps[k]), k, raw=raw, outputs=outs)
        if route_xy is not None:
            d = np.hypot(route_xy[:, 0] - p.x, route_xy[:, 1] - p.y)
            i = int(np.argmin(d))
            t_ = route_xy[min(i + 1, len(d) - 1)] - route_xy[max(i - 1, 0)]
            ct = float(np.cross(t_ / max(np.hypot(*t_), 1e-9), [p.x - route_xy[i, 0], p.y - route_xy[i, 1]]))
            he = float((psi - np.arctan2(t_[1], t_[0]) + np.pi) % (2 * np.pi) - np.pi)
            rs = float(np.sum(np.hypot(*np.diff(route_xy[: i + 1], axis=0).T))) if i else 0.0
            lim.append(route.speed_limit[i] if len(route.speed_limit) else np.nan)
        else:
            ct = he = rs = np.nan
            lim.append(np.nan)
        near = actors[np.argmin(np.hypot(actors[:, 2], actors[:, 3]))] if len(actors) else None
        if near is not None and np.hypot(near[2], near[3]) > DIAG_RANGE:
            near = None  # run_episode's nearest-object columns stop at 40 m
        hit = 0  # collision code like run_episode's INFRACTION_KEYS: 1 pedestrian, 2 vehicle
        box = (p.x + OFF * c, p.y + OFF * s, psi, PARAMS.length, PARAMS.width)
        for t in objs.tracks if objs is not None else []:
            if obb_overlap(box, (t.position.x, t.position.y, t.yaw, t.size.x, t.size.y)):
                hit = 1 if int(t.cls) == 3 else max(hit, 2) if hit != 1 else 1
        nan = np.nan
        for key, val in (("vx", v.x), ("vy", v.y), ("cross_track", ct), ("heading_err", he), ("steer", ego["steer"]),
                         ("throttle", ego["throttle"]), ("brake", ego["brake"]), ("ax", ego["ax"]),
                         ("solve_ms", diag.solve_time_ms if diag else nan), ("mu_est", nan), ("mu_true", nan),
                         ("slack_f", diag.slack_friction_max if diag else nan), ("ttc_min", np.inf),
                         ("route_s", rs), ("infraction", hit), ("obj_dx", near[2] if near is not None else nan),
                         ("obj_dy", near[3] if near is not None else nan), ("obj_vx", near[9] if near is not None else nan),
                         ("obj_vy", near[10] if near is not None else nan)):  # fmt: skip
            cols[key].append(val)
        if k:
            cols["infraction"][k - 1] = max(
                cols["infraction"][k - 1], hit
            )  # contact is seen in the post-step pose of the step
        cols["infraction"][k] = 0
    odom_recv = {float(s): r for s, (r, _) in zip(stamps, odoms, strict=True)}
    tm = timing(msgs, odom_recv, dt)
    for topic, lst in msgs.items():
        if lst:
            w.set_static(
                f"timing:{topic}",
                np.array([[_sec(m.header.stamp) if hasattr(m, "header") else np.nan, r] for r, m in lst]),
            )
    if route_xy is not None:
        w.set_static("route_xy", route_xy)
    if nodes:
        meta = {**(meta or {}), "watchdog_nodes": nodes}
    w.finalize(
        {
            **git_info(),
            "host": platform.node(),
            "backend": "ros-litesim",
            "source": "rosbag2",
            "bag": str(bag),
            "ros_timing": tm,
            "duplicate_stamps": dups,
            "infractions_observed": ["collision_pedestrian", "collision_vehicle"],
            "infractions_not_observable": [
                "red_light",
                "stop_sign",
                "off_road",
                "timeout",
                "collision_static",
            ],
            "topics": sorted(t for t, lst in msgs.items() if lst),
            **(meta or {}),
            "outcome": {"infractions": result.get("infractions")} if result else {},
        },
        trace={k: np.asarray(v, float) for k, v in cols.items()},
        route_length=route_len,
        speed_limit=np.array(lim),
    )
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("bag", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--scenario")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--host", help="recorded host name (default: this machine)")
    ap.add_argument("--result", type=Path, help="litesim_node result_path JSON (infractions, tick stats)")
    a = ap.parse_args(argv)
    meta = {k: v for k, v in (("scenario", a.scenario), ("seed", a.seed), ("host", a.host)) if v is not None}
    res = json.loads(a.result.read_text()) if a.result else None
    print(convert(a.bag, a.out, meta, res))


if __name__ == "__main__":
    main()
