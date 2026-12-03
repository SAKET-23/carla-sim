"""Convert a KITTI odometry sequence to a ROS 2 bag (db3) with LiDAR-frame ground truth (X0 A15).

Reads <kitti>/sequences/<seq>/{velodyne/*.bin,times.txt,calib.txt} and <kitti>/poses/<seq>.txt. Writes
/kitti/velo/pointcloud, /kitti/gtruth/odom (LiDAR poses, T_velo = Tr^-1 T_cam Tr) and /tf_static.
"""

import argparse
from pathlib import Path

import numpy as np

from hybrid_av.sensors.lidar_fields import LIDAR_DTYPE

XYZI = np.dtype(
    {"names": ["x", "y", "z", "intensity"], "formats": ["<f4"] * 4, "offsets": [0, 4, 8, 12], "itemsize": 16}
)
_DATATYPE = {np.dtype("<f4"): 7, np.dtype("<u2"): 4}  # sensor_msgs/PointField
SWEEP_S = 0.1


def lidar_poses(Tr: np.ndarray, cam_poses: np.ndarray) -> np.ndarray:
    return np.linalg.inv(Tr) @ cam_poses @ Tr


def _quat(R: np.ndarray) -> tuple[float, float, float, float]:
    """(x, y, z, w) of a rotation matrix (Shepperd)."""
    t = np.trace(R)
    if t > 0:
        s = 2 * np.sqrt(t + 1)
        return (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, s / 4
    i = int(np.argmax(np.diag(R)))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = 2 * np.sqrt(1 + R[i, i] - R[j, j] - R[k, k])
    q = np.zeros(4)
    q[i], q[3] = s / 4, (R[k, j] - R[j, k]) / s
    q[j], q[k] = (R[j, i] + R[i, j]) / s, (R[k, i] + R[i, k]) / s
    return tuple(q)


def _read_tr(calib: Path) -> np.ndarray:
    for line in calib.read_text().splitlines():  # FileNotFoundError if absent
        if line.startswith("Tr:"):
            return np.vstack([np.array(line[3:].split(), float).reshape(3, 4), [0, 0, 0, 1]])
    raise ValueError(f"{calib}: no 'Tr:' line")


def _synth(pts: np.ndarray) -> np.ndarray:
    """Add `ring` (from elevation, 64 beams, ring 0 = +2 deg top, 63 = -24.8 deg) and `time` (from azimuth) to xyzi points."""
    out = np.zeros(len(pts), LIDAR_DTYPE)
    for n in XYZI.names:
        out[n] = pts[n]
    r = np.hypot(pts["x"], pts["y"])
    elev = np.degrees(np.arctan2(pts["z"], r))
    out["ring"] = np.clip(np.round((2.0 - elev) / 26.8 * 63), 0, 63)
    out["time"] = np.mod(np.arctan2(pts["y"], pts["x"]), 2 * np.pi) / (2 * np.pi) * SWEEP_S * (1 - 1e-6)
    return out


def kitti_to_bag(kitti_dir: Path, seq: str, out_bag: Path, *, synth_time: bool = False) -> None:
    from rosbags.interfaces import Qos, QosDurability, QosHistory, QosLiveliness, QosReliability, QosTime
    from rosbags.rosbag2 import Writer
    from rosbags.typesys import Stores, get_typestore

    kitti_dir, out_bag = Path(kitti_dir), Path(out_bag)
    sdir = kitti_dir / "sequences" / seq
    Tr = _read_tr(sdir / "calib.txt")
    scans = sorted((sdir / "velodyne").glob("*.bin"))
    times = np.loadtxt(sdir / "times.txt", ndmin=1)
    cam = np.loadtxt(kitti_dir / "poses" / f"{seq}.txt", ndmin=2)
    if cam.shape[1] != 12:
        raise ValueError(f"poses/{seq}.txt rows must have 12 numbers, got {cam.shape[1]}")
    if not (len(scans) == len(cam) == len(times)):
        raise ValueError(f"{len(scans)} scans, {len(cam)} poses, {len(times)} times: counts must match")
    cam = np.concatenate([cam.reshape(-1, 3, 4), np.tile([0, 0, 0, 1.0], (len(cam), 1, 1))], axis=1)
    poses = lidar_poses(Tr, cam)

    ts = get_typestore(Stores.ROS2_HUMBLE)
    T = ts.types
    dtype = LIDAR_DTYPE if synth_time else XYZI
    fields = [
        T["sensor_msgs/msg/PointField"](n, dtype.fields[n][1], _DATATYPE[dtype.fields[n][0]], 1)
        for n in dtype.names
    ]
    out_bag.parent.mkdir(parents=True, exist_ok=True)
    with Writer(out_bag, version=8) as w:
        c_pc = w.add_connection("/kitti/velo/pointcloud", "sensor_msgs/msg/PointCloud2", typestore=ts)
        c_od = w.add_connection("/kitti/gtruth/odom", "nav_msgs/msg/Odometry", typestore=ts)
        latched = Qos(
            QosHistory.KEEP_LAST, 1, QosReliability.RELIABLE, QosDurability.TRANSIENT_LOCAL,
            QosTime(0, 0), QosTime(0, 0), QosLiveliness.AUTOMATIC, QosTime(0, 0), False,
        )  # fmt: skip
        c_tf = w.add_connection(
            "/tf_static", "tf2_msgs/msg/TFMessage", typestore=ts, offered_qos_profiles=[latched]
        )

        def header(t_ns, frame):
            return T["std_msgs/msg/Header"](
                T["builtin_interfaces/msg/Time"](t_ns // 10**9, t_ns % 10**9), frame
            )

        # camera_left in the LiDAR frame is Tr^-1 (Tr maps velodyne points to camera points)
        Ti = np.linalg.inv(Tr)
        q = _quat(Ti[:3, :3])
        tf = T["geometry_msgs/msg/TransformStamped"](
            header(0, "velodyne"),
            "camera_left",
            T["geometry_msgs/msg/Transform"](
                T["geometry_msgs/msg/Vector3"](*Ti[:3, 3]), T["geometry_msgs/msg/Quaternion"](*q)
            ),
        )
        w.write(c_tf, 0, ts.serialize_cdr(T["tf2_msgs/msg/TFMessage"]([tf]), "tf2_msgs/msg/TFMessage"))

        for f, t, P in zip(scans, times, poses, strict=True):
            t_ns = round(t * 1e9)
            pts = np.fromfile(f, dtype="<f4").reshape(-1, 4).view(XYZI).ravel()
            pts = _synth(pts) if synth_time else pts
            msg = T["sensor_msgs/msg/PointCloud2"](
                header(t_ns, "velodyne"), 1, len(pts), fields, False, dtype.itemsize,
                dtype.itemsize * len(pts), np.frombuffer(pts.tobytes(), np.uint8), True,
            )  # fmt: skip
            w.write(c_pc, t_ns, ts.serialize_cdr(msg, "sensor_msgs/msg/PointCloud2"))
            q = _quat(P[:3, :3])
            pose = T["geometry_msgs/msg/Pose"](
                T["geometry_msgs/msg/Point"](*P[:3, 3]), T["geometry_msgs/msg/Quaternion"](*q)
            )
            odom = T["nav_msgs/msg/Odometry"](
                header(t_ns, "kitti_init"),
                "velodyne",
                T["geometry_msgs/msg/PoseWithCovariance"](pose, np.zeros(36)),
                T["geometry_msgs/msg/TwistWithCovariance"](
                    T["geometry_msgs/msg/Twist"](
                        T["geometry_msgs/msg/Vector3"](0.0, 0.0, 0.0),
                        T["geometry_msgs/msg/Vector3"](0.0, 0.0, 0.0),
                    ),
                    np.zeros(36),
                ),
            )
            w.write(c_od, t_ns, ts.serialize_cdr(odom, "nav_msgs/msg/Odometry"))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(
        description=__doc__
        + "\nKITTI has no per-point time: --synth-time adds a synthetic `time` (from azimuth, within a 0.1 s "
        "sweep, increasing counter-clockwise from +x; a real HDL-64 spins clockwise with the seam behind the car) and an approximate `ring` (from elevation angle, ring 0 = top beam at +2 deg like CARLA), only to exercise deskew code.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--kitti", type=Path, required=True)
    ap.add_argument("--seq", default="00")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--synth-time", action="store_true", help="add synthetic ring and time fields")
    a = ap.parse_args(argv)
    kitti_to_bag(a.kitti, a.seq, a.out, synth_time=a.synth_time)


if __name__ == "__main__":
    main()
