"""KITTI odometry seq 07 + raw drive 2011_09_30_drive_0027 OXTS -> one ROS 2 bag for the X4 containers (host, needs rosbags).

usage: make_kitti07_bag.py KITTI_DIR X4_DIR OUT_BAG   (KITTI_DIR has sequences/07/{velodyne,calib.txt,times.txt}; X4_DIR is fetch_kitti07.py's DEST)
Topics: /velodyne_points (xyz, intensity, ring, time; frame velodyne), /imu (OXTS accel and gyro rotated into the LiDAR axes, 100 Hz),
/odom_tf as /tf (odom->velodyne dead reckoning from OXTS forward speed and yaw rate: the wheel-odometry stand-in for slam_toolbox),
/left/image_raw, /right/image_raw (gray, rectified) with camera_info (frame cam0). Stamps are seconds since the first scan, like times.txt.
"""

import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import kitti_to_bag as k

from hybrid_av.localization.attitude import complementary_attitude

D = "2011_09_30_drive_0027"


def _calib(p: Path) -> dict:
    return {
        ln.split(":")[0]: np.array(ln.split(":")[1].split(), float)
        for ln in p.read_text().splitlines()
        if ":" in ln
    }


def _ts(p: Path) -> np.ndarray:  # 'YYYY-MM-DD HH:MM:SS.nnnnnnnnn' -> seconds of day
    out = []
    for ln in p.read_text().split("\n"):
        if ln.strip():
            h, m, s = ln.split()[1].split(":")
            out.append(int(h) * 3600 + int(m) * 60 + float(s))
    return np.array(out)


def main(kitti: Path, x4: Path, out: Path) -> None:
    from rosbags.rosbag2 import Writer
    from rosbags.typesys import Stores, get_typestore

    ts = get_typestore(Stores.ROS2_HUMBLE)
    T = ts.types
    sdir = kitti / "sequences/07"
    cal = _calib(sdir / "calib.txt")
    times = np.loadtxt(sdir / "times.txt")
    scans = sorted((sdir / "velodyne").glob("*.bin"))
    raw = next(x4.glob(f"*/{D}_sync")) if list(x4.glob(f"*/{D}_sync")) else x4 / D
    t_velo = _ts(raw / "velodyne_points/timestamps.txt")[: len(scans)]
    off = t_velo[0]  # raw clock of the first scan = stamp 0
    oxts_dir = next(x4.glob(f"*/{D}_extract/oxts"))
    t_oxts = _ts(oxts_dir / "timestamps.txt")
    ox = np.array([np.loadtxt(f) for f in sorted((oxts_dir / "data").glob("*.txt"))])
    ic = _calib(next(x4.glob("*/calib_imu_to_velo.txt")))
    Rv = ic["R"].reshape(3, 3)  # imu -> velodyne axes
    keep = (t_oxts - off > -0.2) & (t_oxts - off < times[-1] + 0.2)

    def hdr(t, frame):
        ns = round(t * 1e9)
        return T["std_msgs/msg/Header"](T["builtin_interfaces/msg/Time"](ns // 10**9, ns % 10**9), frame)

    def fields(dt):
        return [
            T["sensor_msgs/msg/PointField"](n, dt.fields[n][1], k._DATATYPE[dt.fields[n][0]], 1)
            for n in dt.names
        ]

    def cam_info(P, t, frame):
        K = [P[0], 0, P[2], 0, P[5], P[6], 0, 0, 1.0]
        return T["sensor_msgs/msg/CameraInfo"](
            hdr(t, frame), 370, 1226, "plumb_bob", np.zeros(5), np.array(K), np.eye(3).ravel(), np.array(P),
            0, 0, T["sensor_msgs/msg/RegionOfInterest"](0, 0, 0, 0, False),
        )  # fmt: skip

    out = Path(out)
    with Writer(out, version=8) as w:
        con = {n: w.add_connection(n, m, typestore=ts) for n, m in [
            ("/velodyne_points", "sensor_msgs/msg/PointCloud2"), ("/imu", "sensor_msgs/msg/Imu"),
            ("/tf", "tf2_msgs/msg/TFMessage"), ("/left/image_raw", "sensor_msgs/msg/Image"),
            ("/right/image_raw", "sensor_msgs/msg/Image"), ("/left/camera_info", "sensor_msgs/msg/CameraInfo"),
            ("/right/camera_info", "sensor_msgs/msg/CameraInfo")]}  # fmt: skip

        def put(name, t, msg):
            w.write(con[name], round(t * 1e9), ts.serialize_cdr(msg, msg.__msgtype__))

        for i, f in enumerate(scans):
            t = times[i]
            pts = k._synth(np.fromfile(f, "<f4").reshape(-1, 4).view(k.XYZI).ravel())
            put("/velodyne_points", t, T["sensor_msgs/msg/PointCloud2"](
                hdr(t, "velodyne"), 1, len(pts), fields(k.LIDAR_DTYPE), False, k.LIDAR_DTYPE.itemsize,
                k.LIDAR_DTYPE.itemsize * len(pts), np.frombuffer(pts.tobytes(), np.uint8), True))  # fmt: skip
            for side, cam, P in (("left", "image_0", cal["P0:"]), ("right", "image_1", cal["P1:"])):
                im = np.asarray(Image.open(x4 / f"dataset/sequences/07/{cam}/{i:06d}.png"))
                put(f"/{side}/image_raw", t, T["sensor_msgs/msg/Image"](
                    hdr(t, "cam0"), im.shape[0], im.shape[1], "mono8", 0, im.shape[1], np.ascontiguousarray(im).ravel()))  # fmt: skip
                put(f"/{side}/camera_info", t, cam_info(P, t, "cam0"))

        to = t_oxts[keep] - off
        a_v, g_v = ox[keep][:, 11:14] @ Rv.T, ox[keep][:, 17:20] @ Rv.T
        # LIO-SAM reads the IMU orientation: the 9-axis complementary filter of A7 with the OXTS heading as the compass
        quat = complementary_attitude(to, a_v, g_v, ox[keep][:, 5])
        x = y = th = 0.0
        for j, (t, o) in enumerate(zip(to, ox[keep], strict=True)):
            if j:
                dt = t - to[j - 1]
                x, y = x + o[8] * np.cos(th) * dt, y + o[8] * np.sin(th) * dt
                th += o[22] * dt
            put("/imu", t, T["sensor_msgs/msg/Imu"](
                hdr(t, "velodyne"), T["geometry_msgs/msg/Quaternion"](*quat[j]), np.zeros(9),
                T["geometry_msgs/msg/Vector3"](*g_v[j]), np.zeros(9), T["geometry_msgs/msg/Vector3"](*a_v[j]), np.zeros(9)))  # fmt: skip
            tf = T["geometry_msgs/msg/TransformStamped"](
                hdr(t, "odom"), "velodyne", T["geometry_msgs/msg/Transform"](
                    T["geometry_msgs/msg/Vector3"](x, y, 0.0),
                    T["geometry_msgs/msg/Quaternion"](0.0, 0.0, np.sin(th / 2), np.cos(th / 2))))  # fmt: skip
            put("/tf", t, T["tf2_msgs/msg/TFMessage"]([tf]))
    shutil.copy(
        sdir / "calib.txt", out / "calib.txt"
    )  # the containers read the camera-LiDAR Tr and the IMU extrinsic from the bag dir
    shutil.copy(next(x4.glob("*/calib_imu_to_velo.txt")), out / "calib_imu_to_velo.txt")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:4]))
