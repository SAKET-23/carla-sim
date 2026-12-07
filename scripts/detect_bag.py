"""Offline detection on a bag: run TorchDetector on every lidar cloud and write a new bag with /perception/detections3d.

    uv run python scripts/detect_bag.py --bag IN --out OUT --checkpoint PATH [--device cpu|cuda]

Uses `rosbags` (pure Python, no ROS install). The other bag scripts import the helpers below (typestore, read_bag,
blank, cloud_xyzi, boxes_from_msg) so there is one set of message definitions. The cloud is handed to the detector
as recorded: the lidar-to-base_link mount is not applied (shortcut: identity mount, add `--rig` when the X0 B3 bags
show a non-zero mount).
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import yaml
from rosbags.rosbag2 import Reader, Writer
from rosbags.typesys import Stores, get_types_from_msg, get_typestore

ROOT = Path(__file__).resolve().parents[1]
LIDAR, DETS = "/carla/ego/lidar/points", "/perception/detections3d"
_VISION = {  # vision_msgs 4.x (ROS 2 Humble); rosbags ships no vision_msgs
    "vision_msgs/msg/Detection3DArray": "std_msgs/Header header\nvision_msgs/Detection3D[] detections",
    "vision_msgs/msg/Detection3D": "std_msgs/Header header\nvision_msgs/ObjectHypothesisWithPose[] results\n"
    "vision_msgs/BoundingBox3D bbox\nstring id",
    "vision_msgs/msg/ObjectHypothesisWithPose": "vision_msgs/ObjectHypothesis hypothesis\n"
    "geometry_msgs/PoseWithCovariance pose",
    "vision_msgs/msg/ObjectHypothesis": "string class_id\nfloat64 score",
    "vision_msgs/msg/BoundingBox3D": "geometry_msgs/Pose center\ngeometry_msgs/Vector3 size",
}
_NP = {1: "i1", 2: "u1", 3: "i2", 4: "u2", 5: "i4", 6: "u4", 7: "f4", 8: "f8"}  # PointField datatype -> numpy


def typestore():
    ts = get_typestore(Stores.ROS2_HUMBLE)
    types = {}
    for name, text in _VISION.items():
        types.update(get_types_from_msg(text, name))
    for f in (ROOT / "ros2_ws/src/hybrid_av_msgs/msg").glob("*.msg"):
        if f.stem in ("Track", "TrackArray"):
            types.update(get_types_from_msg(f.read_text(), f"hybrid_av_msgs/msg/{f.stem}"))
    ts.register(types)
    return ts


def blank(ts, msgtype, /, **over):
    """Default-valued message `msgtype`; `over` sets top-level fields."""

    def make(kind, desc):
        if kind == 1:
            return (
                ""
                if desc[0] == "string"
                else False
                if desc[0] == "bool"
                else 0.0
                if "float" in desc[0]
                else 0
            )
        if kind == 2:
            return blank(ts, desc)
        (sk, sd), n = desc
        if sk == 1:
            return np.zeros(n, np.dtype(_dt(sd[0])))
        return [make(sk, sd) for _ in range(n)]

    def _dt(t):
        return {"float32": "f4", "float64": "f8", "uint8": "u1"}.get(t, "i8")

    fields = {}
    for f, (kind, desc) in ts.fielddefs[msgtype][1]:
        if kind == 4:  # sequence: empty (uint8[] data stays a numpy array)
            fields[f] = np.zeros(0, np.uint8) if desc[0][0] == 1 and desc[0][1][0] == "uint8" else []
        else:
            fields[f] = make(kind, desc)
    return ts.types[msgtype](**{**fields, **over})


def read_bag(path, topics, ts=None):
    """Yield (topic, t_ns, msg) of a rosbag2 directory (sqlite3 or mcap)."""
    ts = ts or typestore()
    with Reader(path) as r:
        for conn, t_ns, raw in r.messages(connections=[c for c in r.connections if c.topic in topics]):
            yield conn.topic, t_ns, ts.deserialize_cdr(raw, conn.msgtype)


def write_bag(path, items, ts=None):
    """items: (topic, t_ns, msgtype, msg)."""
    ts = ts or typestore()
    with Writer(path, version=9) as w:
        conns = {}
        for topic, t_ns, mt, msg in items:
            if topic not in conns:
                conns[topic] = w.add_connection(topic, mt, typestore=ts)
            c = conns[topic]
            w.write(c, t_ns, ts.serialize_cdr(msg, mt))


def cloud_array(msg) -> np.ndarray:
    """Structured array of a PointCloud2, one named column per field."""
    dt = np.dtype({"names": [f.name for f in msg.fields], "formats": [_NP[f.datatype] for f in msg.fields],
                   "offsets": [f.offset for f in msg.fields], "itemsize": msg.point_step})  # fmt: skip
    return np.frombuffer(bytes(msg.data), dtype=dt, count=msg.width * msg.height)


def cloud_xyzi(msg) -> np.ndarray:
    c = cloud_array(msg)
    return np.column_stack([c["x"], c["y"], c["z"], c["intensity"]]).astype(np.float32)


def stamp_ns(m) -> int:
    return m.header.stamp.sec * 10**9 + m.header.stamp.nanosec


def detections_msg(ts, stamp, boxes, frame="base_link"):
    """Detection3DArray with the cloud's stamp (the inverse of tracker_node's boxes_from_detection_array)."""
    hdr = blank(ts, "std_msgs/msg/Header", stamp=stamp, frame_id=frame)
    dets = []
    for b in boxes:
        d = blank(ts, "vision_msgs/msg/Detection3D", header=hdr)
        c = d.bbox.center
        c.position.x, c.position.y, c.position.z = float(b.x), float(b.y), float(b.z)
        c.orientation.z, c.orientation.w = float(np.sin(b.yaw / 2)), float(np.cos(b.yaw / 2))
        d.bbox.size.x, d.bbox.size.y, d.bbox.size.z = float(b.length), float(b.width), float(b.height)
        h = blank(ts, "vision_msgs/msg/ObjectHypothesisWithPose")
        h.hypothesis.class_id, h.hypothesis.score = b.cls.name, float(b.score)
        d.results = [h]
        dets.append(d)
    return blank(ts, "vision_msgs/msg/Detection3DArray", header=hdr, detections=dets)


def boxes_from_msg(msg):
    from hybrid_av.perception.base import Box3D
    from hybrid_av.types import ObjectClass

    out = []
    for d in msg.detections:
        c, s, h = d.bbox.center, d.bbox.size, d.results[0].hypothesis
        yaw = 2 * np.arctan2(c.orientation.z, c.orientation.w)
        out.append(Box3D(c.position.x, c.position.y, c.position.z, s.x, s.y, s.z, float(yaw),
                         ObjectClass[h.class_id], h.score))  # fmt: skip
    return out


def detect_bag(bag_in, bag_out, detector) -> int:
    """Copy every message of `bag_in` to `bag_out` and add one detections3d message per cloud (same stamp)."""
    ts = typestore()
    n = 0
    with Reader(bag_in) as r, Writer(bag_out, version=9) as w:
        conns = {c.topic: w.add_connection(c.topic, c.msgtype, typestore=ts) for c in r.connections}
        types = {c.topic: c.msgtype for c in r.connections}
        conns[DETS] = conns.get(DETS) or w.add_connection(
            DETS, "vision_msgs/msg/Detection3DArray", typestore=ts
        )
        for conn, t_ns, raw in r.messages():
            w.write(conns[conn.topic], t_ns, raw)
            if conn.topic == LIDAR:
                m = ts.deserialize_cdr(raw, types[LIDAR])
                msg = detections_msg(ts, m.header.stamp, detector(cloud_xyzi(m)))
                w.write(conns[DETS], t_ns, ts.serialize_cdr(msg, "vision_msgs/msg/Detection3DArray"))
                n += 1
    return n


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--bag", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--config", type=Path, default=ROOT / "configs/perception/detection3d.yaml")
    a = ap.parse_args(argv)
    from hybrid_av.perception.detection_torch import build

    cfg = yaml.safe_load(a.config.read_text()) if a.config.exists() else {}
    n = detect_bag(a.bag, a.out, build({**cfg, "checkpoint": a.checkpoint, "device": a.device}))
    print(f"{n} clouds -> {a.out}")
    return n


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
