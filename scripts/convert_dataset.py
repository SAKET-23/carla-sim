"""Convert a public LiDAR dataset to a ROS 2 bag plus a TUM ground-truth file (X4 A4). KITTI: use kitti_to_bag.py.

ncd:    <src>/clouds/<sec>_<nsec>.pcd + <src>/registered_poses.csv (sec,nsec,x,y,z,qx,qy,qz,qw; Newer College)
spires: <src>/lidar-clouds/<sec>.<frac>.pcd + <src>/gt-tum.txt (TUM; Oxford Spires)
Spires layout checked against the real download (A5): PCDs carry padding fields, per-point `timestamp` and `ring`; gt-tum.txt poses are the base frame and are converted to LiDAR poses (T_base_lidar from configs/sensor.yaml).
"""

import argparse
import importlib.util
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

CLOUD_TOPIC, GT_TOPIC = "/lidar/points", "/gtruth/odom"
_X0 = importlib.util.spec_from_file_location("kitti_to_bag", Path(__file__).with_name("kitti_to_bag.py"))
k2b = importlib.util.module_from_spec(_X0)
_X0.loader.exec_module(k2b)  # reuse X0's XYZI dtype, PointField map and quaternion helper


_PCD_TYPES = {
    ("F", 4): "<f4",
    ("F", 8): "<f8",
    ("U", 1): "u1",
    ("U", 2): "<u2",
    ("U", 4): "<u4",
    ("I", 4): "<i4",
}


def read_pcd(path: Path) -> np.ndarray:
    """Binary PCD to (N,) XYZI. Any field layout: SIZE/TYPE/COUNT build the record dtype, `_` padding is skipped."""
    raw = Path(path).read_bytes()
    head, sep, body = raw.partition(b"DATA binary\n")
    if not sep:
        raise ValueError(f"{path}: only binary PCD is supported")
    kv = {l.split()[0]: l.split()[1:] for l in head.decode().splitlines() if l and not l.startswith("#")}
    fields = []
    for i, (n, s, t, c) in enumerate(zip(kv["FIELDS"], kv["SIZE"], kv["TYPE"], kv["COUNT"], strict=True)):
        if n == "_":  # padding: an opaque blob of COUNT bytes
            fields.append((f"pad{i}", f"V{int(c) * int(s)}"))
        else:
            fields.append((n, _PCD_TYPES[t, int(s)] if c == "1" else (_PCD_TYPES[t, int(s)], int(c))))
    a = np.frombuffer(body, np.dtype(fields), count=int(kv["POINTS"][0]))
    out = np.zeros(len(a), k2b.XYZI)
    for n in k2b.XYZI.names:
        if n in a.dtype.names:
            out[n] = a[n]
    return out


def _stamp_ns(name: str, ncd: bool) -> int:
    if ncd:
        sec, nsec = name.split("_")
        return int(sec) * 10**9 + int(nsec)
    return round(float(name) * 1e9)


def _load(kind: str, src: Path):
    """(scan files, scan stamps ns, gt (N, 8) TUM array)."""
    ncd = kind == "ncd"
    files = sorted(
        (src / ("clouds" if ncd else "lidar-clouds")).glob("*.pcd"), key=lambda f: _stamp_ns(f.stem, ncd)
    )
    ns = [_stamp_ns(f.stem, ncd) for f in files]
    if ncd:
        c = np.loadtxt(src / "registered_poses.csv", delimiter=",", skiprows=1, ndmin=2)
        gt = np.c_[c[:, 0] + c[:, 1] * 1e-9, c[:, 2:]]
    else:
        gt = np.loadtxt(src / "gt-tum.txt", ndmin=2)
        # configs/sensor.yaml T_base_lidar: t (0, 0, 0.124), q (0, 0, 1, 0); lidar pose = T_world_base @ T_base_lidar
        R = Rotation.from_quat(gt[:, 4:8]) * Rotation.from_quat([0, 0, 1, 0])
        gt = np.c_[gt[:, 0], gt[:, 1:4] + Rotation.from_quat(gt[:, 4:8]).apply([0, 0, 0.124]), R.as_quat()]
    return files, ns, gt


def convert(kind: str, src: Path, out_bag: Path, gt_out: Path) -> None:
    from rosbags.rosbag2 import Writer
    from rosbags.typesys import Stores, get_typestore

    files, ns, gt = _load(kind, Path(src))
    if not files:
        raise ValueError(f"{src}: no scans found")
    ts = get_typestore(Stores.ROS2_HUMBLE)
    T = ts.types
    dt = k2b.XYZI
    fields = [
        T["sensor_msgs/msg/PointField"](n, dt.fields[n][1], k2b._DATATYPE[dt.fields[n][0]], 1)
        for n in dt.names
    ]

    def header(t_ns, frame):
        return T["std_msgs/msg/Header"](T["builtin_interfaces/msg/Time"](t_ns // 10**9, t_ns % 10**9), frame)

    out_bag = Path(out_bag)
    out_bag.parent.mkdir(parents=True, exist_ok=True)
    with Writer(out_bag, version=8) as w:
        c_pc = w.add_connection(CLOUD_TOPIC, "sensor_msgs/msg/PointCloud2", typestore=ts)
        c_od = w.add_connection(GT_TOPIC, "nav_msgs/msg/Odometry", typestore=ts)
        for f, t_ns in zip(files, ns, strict=True):
            pts = read_pcd(f)
            msg = T["sensor_msgs/msg/PointCloud2"](
                header(t_ns, "lidar"), 1, len(pts), fields, False, dt.itemsize,
                dt.itemsize * len(pts), np.frombuffer(pts.tobytes(), np.uint8), True,
            )  # fmt: skip
            w.write(c_pc, t_ns, ts.serialize_cdr(msg, "sensor_msgs/msg/PointCloud2"))
        z = T["geometry_msgs/msg/Vector3"](0.0, 0.0, 0.0)
        for row in gt:
            t_ns = round(row[0] * 1e9)
            pose = T["geometry_msgs/msg/Pose"](
                T["geometry_msgs/msg/Point"](*row[1:4]), T["geometry_msgs/msg/Quaternion"](*row[4:8])
            )
            odom = T["nav_msgs/msg/Odometry"](
                header(t_ns, "map"), "lidar",
                T["geometry_msgs/msg/PoseWithCovariance"](pose, np.zeros(36)),
                T["geometry_msgs/msg/TwistWithCovariance"](T["geometry_msgs/msg/Twist"](z, z), np.zeros(36)),
            )  # fmt: skip
            w.write(c_od, t_ns, ts.serialize_cdr(odom, "nav_msgs/msg/Odometry"))
    np.savetxt(gt_out, gt, fmt="%.9f")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("kind", choices=["ncd", "spires"])
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--gt-out", type=Path, required=True)
    a = ap.parse_args(argv)
    convert(a.kind, a.src, a.out, a.gt_out)


if __name__ == "__main__":
    main()
