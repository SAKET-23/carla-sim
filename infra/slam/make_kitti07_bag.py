"""KITTI odometry seq 07 + raw drive 2011_09_30_drive_0027 OXTS -> one ROS 2 bag for the X4 containers (host, needs rosbags).

usage: make_kitti07_bag.py KITTI_DIR X4_DIR OUT_BAG N_FRAMES GT.tum   (KITTI_DIR has sequences/07/{calib.txt,times.txt}; X4_DIR is fetch_kitti07.py's DEST with velodyne, gray images, OXTS)
Topics: /velodyne_points (xyz, intensity, ring, time; frame velodyne), /imu (OXTS accel and gyro rotated into the LiDAR axes, 100 Hz),
/odom_tf as /tf (odom->velodyne dead reckoning from OXTS forward speed and yaw rate: the wheel-odometry stand-in for slam_toolbox),
/left/image_raw, /right/image_raw (gray, rectified) with camera_info (frame cam0). Stamps are seconds since the first scan, like times.txt; a cloud header is the sweep start, times.txt[i] - 0.05, and the cloud is recorded 20 ms after its sweep ends, so the IMU covers the whole sweep when it arrives.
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
    out = {}
    for ln in p.read_text().splitlines():
        key, _, val = ln.partition(":")
        if key.strip() in {"R", "T", "P0", "P1"}:
            out[key.strip()] = np.array(val.split(), float)
    return out


def _ts(p: Path) -> np.ndarray:  # 'YYYY-MM-DD HH:MM:SS.nnnnnnnnn' -> seconds of day
    out = []
    for ln in p.read_text().split("\n"):
        if ln.strip():
            h, m, s = ln.split()[1].split(":")
            out.append(int(h) * 3600 + int(m) * 60 + float(s))
    return np.array(out)


STAMP0 = 1.0  # all stamps +1 s: rosbag2 metadata cannot hold negative times (IMU starts before the first scan); rebase_tum --shift undoes it


# Velodyne HDL-64E vertical angles (manual): upper block 32 lasers +2.0 to -8.33 deg, lower block 32 lasers -8.83 to -24.33 deg;
# the uniform ring of kitti_to_bag._synth straddles them, which breaks LIO-SAM's range image.
HDL64_DEG = np.r_[2.0 - np.arange(32) / 3.0, -8.83 - np.arange(32) * 0.5]


def main(kitti: Path, x4: Path, out: Path, n_frames: int, gt: Path) -> None:
    from rosbags.rosbag2 import Writer
    from rosbags.typesys import Stores, get_typestore

    ts = get_typestore(Stores.ROS2_HUMBLE)
    T = ts.types
    sdir = kitti / "sequences/07"
    cal = _calib(sdir / "calib.txt")
    scans = sorted((x4 / "dataset/sequences/07/velodyne").glob("*.bin"))[:n_frames]
    assert [f.stem for f in scans] == [f"{i:06d}" for i in range(len(scans))], (
        "velodyne frames must be a contiguous prefix"
    )
    times = np.loadtxt(sdir / "times.txt")[: len(scans)]
    stereo = all(
        (x4 / f"dataset/sequences/07/image_{c}/{len(scans) - 1:06d}.png").exists() for c in (0, 1)
    )  # images may still be downloading
    raw = next(x4.glob(f"*/{D}_sync")) if list(x4.glob(f"*/{D}_sync")) else x4 / D
    t_velo = _ts(raw / "velodyne_points/timestamps.txt")[: len(scans)]
    off = t_velo[0]  # raw clock of the first scan = stamp 0
    oxts_dir = next(x4.glob(f"*/{D}_extract/oxts"))
    t_oxts = _ts(oxts_dir / "timestamps.txt")

    ic = _calib(next(x4.glob("*/calib_imu_to_velo.txt")))
    Rv = ic["R"].reshape(3, 3)  # imu -> velodyne axes
    keep = (t_oxts - off > -0.2) & (t_oxts - off < times[-1] + 0.2)
    ox = np.zeros((len(t_oxts), 30))
    ox[keep] = [
        np.loadtxt(oxts_dir / f"data/{i:010d}.txt") for i in np.flatnonzero(keep)
    ]  # FileNotFoundError: fetch more OXTS or lower N_FRAMES

    def hdr(t, frame):
        ns = round((t + STAMP0) * 1e9)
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

        def put(name, t, msg, lag=0.0):  # lag: record time after the header stamp
            w.write(con[name], round((t + lag + STAMP0) * 1e9), ts.serialize_cdr(msg, msg.__msgtype__))

        for i, f in enumerate(scans):
            t = times[i] - k.SWEEP_S / 2  # header stamp = sweep start; ground truth is at times[i]
            pts = k._synth(np.fromfile(f, "<f4").reshape(-1, 4).view(k.XYZI).ravel())
            # KITTI sweeps start behind the car and the odometry stamp is the forward-facing moment, i.e. mid-sweep: header = stamp - 0.05
            elev = np.degrees(np.arctan2(pts["z"], np.hypot(pts["x"], pts["y"])))
            pts["ring"] = np.abs(elev[:, None] - HDL64_DEG[None]).argmin(1)
            pts["time"] = (np.arctan2(pts["y"], pts["x"]) + np.pi) / (2 * np.pi) * k.SWEEP_S * (1 - 1e-6)
            put(
                "/velodyne_points",
                t,
                T["sensor_msgs/msg/PointCloud2"](
                    hdr(t, "velodyne"),
                    1,
                    len(pts),
                    fields(k.LIDAR_DTYPE),
                    False,
                    k.LIDAR_DTYPE.itemsize,
                    k.LIDAR_DTYPE.itemsize * len(pts),
                    np.frombuffer(pts.tobytes(), np.uint8),
                    True,
                ),
                lag=k.SWEEP_S + 0.02,
            )  # fmt: skip  (a sweep is received when it ends)
            for side, cam, P in (
                (("left", "image_0", cal["P0"]), ("right", "image_1", cal["P1"])) if stereo else ()
            ):
                im = np.asarray(Image.open(x4 / f"dataset/sequences/07/{cam}/{i:06d}.png"))
                put(f"/{side}/image_raw", times[i], T["sensor_msgs/msg/Image"](
                    hdr(times[i], "cam0"), im.shape[0], im.shape[1], "mono8", 0, im.shape[1], np.ascontiguousarray(im).ravel()))  # fmt: skip
                put(f"/{side}/camera_info", times[i], cam_info(P, times[i], "cam0"))

        to = t_oxts[keep] - off
        a_v, g_v = ox[keep][:, 11:14] @ Rv.T, ox[keep][:, 17:20] @ Rv.T
        # LIO-SAM reads the IMU orientation: the 9-axis complementary filter of A7 with the OXTS heading as the compass
        quat = complementary_attitude(to, a_v, g_v, ox[keep][:, 5])
        x = y = th = 0.0
        for j, (t, o) in enumerate(zip(to, ox[keep], strict=True)):
            if (
                j and t > 0
            ):  # the odom frame is the first scan's frame (t = 0), so nothing is integrated before it
                dt = t - max(to[j - 1], 0.0)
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
        gt, out / "gt.tum"
    )  # first-scan-frame LiDAR ground truth (scripts/kitti_to_bag lineage), for anchoring late starts
    (out / "stamp_offset.txt").write_text(str(STAMP0))
    shutil.copy(
        sdir / "calib.txt", out / "calib.txt"
    )  # the containers read the camera-LiDAR Tr and the IMU extrinsic from the bag dir
    shutil.copy(next(x4.glob("*/calib_imu_to_velo.txt")), out / "calib_imu_to_velo.txt")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:4]), int(sys.argv[4]), Path(sys.argv[5]))
