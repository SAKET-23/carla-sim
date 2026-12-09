"""Extract a CARLA SLAM bag (rosbag2, mcap or db3) into the inputs of slam_benchmark.py / render_slam_evidence.py.

  bag_to_slam_inputs.py --bag DIR --out DIR [--lidar /carla/ego/lidar/points --camera /carla/ego/camera/front/image]

Writes OUT/scans/%06d.bin (x y z intensity float32), OUT/image_2/%06d.jpg (camera frame nearest each scan), OUT/calib.txt (KITTI
style Tr = lidar -> camera optical, P2 from camera_info) and OUT/gt.tum (ground-truth LiDAR pose, rebased to the first scan, one
row per scan stamped with the scan's bag time so slam_benchmark.py pairs them exactly). Mounts come from /tf_static, GT from
the odom topic (map -> base_link), interpolated to each scan's header stamp.
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation, Slerp

OPTICAL = np.array(
    [[0, -1, 0], [0, 0, -1], [1, 0, 0]], float
)  # camera_front (x fwd, y left, z up) -> optical (x right, y down, z fwd)


def lidar_to_optical(t_lidar, t_cam):
    """3x4 Tr taking LiDAR-frame points to the optical frame of a camera whose axes are parallel to the LiDAR's (mounts in base_link)."""
    return np.c_[OPTICAL, OPTICAL @ (np.asarray(t_lidar, float) - np.asarray(t_cam, float))]


def interp_poses(t, t_pose, pos, quat):
    """Position (linear) and rotation (slerp) at times t from a pose series (t_pose increasing)."""
    t = np.clip(t, t_pose[0], t_pose[-1])
    p = np.stack([np.interp(t, t_pose, pos[:, i]) for i in range(3)], 1)
    return p, Slerp(t_pose, Rotation.from_quat(quat))(t).as_matrix()


def _stamp(h):
    return h.stamp.sec + h.stamp.nanosec * 1e-9


def extract(bag, out, lidar_topic, cam_topic, odom_topic):
    from rosbags.highlevel import AnyReader

    out = Path(out)
    for d in ("scans", "image_2"):
        (out / d).mkdir(parents=True, exist_ok=True)
    scans, imgs, odom, tf = [], [], [], {}
    with AnyReader([Path(bag)]) as r:
        want = {lidar_topic, cam_topic, odom_topic, "/tf_static", "/carla/ego/camera/front/camera_info"}
        cons = [c for c in r.connections if c.topic in want]
        k_cam = None
        for con, t_ns, raw in r.messages(connections=cons):
            if con.topic == "/tf_static":
                for tr in r.deserialize(raw, con.msgtype).transforms:
                    v = tr.transform.translation
                    tf[tr.child_frame_id] = np.array([v.x, v.y, v.z])
            elif con.topic.endswith("camera_info"):
                k_cam = (
                    k_cam if k_cam is not None else np.array(r.deserialize(raw, con.msgtype).k).reshape(3, 3)
                )
            elif con.topic == odom_topic:
                m = r.deserialize(raw, con.msgtype)
                p, q = m.pose.pose.position, m.pose.pose.orientation
                odom.append((_stamp(m.header), p.x, p.y, p.z, q.x, q.y, q.z, q.w))
            elif con.topic == lidar_topic:
                m = r.deserialize(raw, con.msgtype)
                f = {x.name: x.offset for x in m.fields}
                a = np.frombuffer(m.data, np.uint8).reshape(-1, m.point_step)
                xyzi = np.stack(
                    [a[:, f[n] : f[n] + 4].copy().view("<f4")[:, 0] for n in ("x", "y", "z", "intensity")], 1
                )
                xyzi.astype(np.float32).tofile(out / "scans" / f"{len(scans):06d}.bin")
                scans.append((t_ns / 1e9, _stamp(m.header)))
            else:
                m = r.deserialize(raw, con.msgtype)
                img = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, -1)[:, :, :3]
                imgs.append(
                    (_stamp(m.header), Image.fromarray(img if m.encoding == "rgb8" else img[:, :, ::-1]))
                )
    scans, odom = np.array(scans), np.array(odom)
    odom = odom[np.argsort(odom[:, 0])]
    p, R = interp_poses(scans[:, 1], odom[:, 0], odom[:, 1:4], odom[:, 4:8])
    t_base_lidar = tf["lidar_top"] - tf["base_link"] if "base_link" in tf else tf["lidar_top"]
    T = np.tile(np.eye(4), (len(scans), 1, 1))
    T[:, :3, :3], T[:, :3, 3] = R, p + R @ t_base_lidar
    T = np.linalg.inv(T[0]) @ T
    q = Rotation.from_matrix(T[:, :3, :3]).as_quat()
    np.savetxt(out / "gt.tum", np.c_[scans[:, 0], T[:, :3, 3], q], fmt="%.9f")
    ts = np.array([i[0] for i in imgs])
    for i, s in enumerate(scans[:, 1]):
        imgs[int(np.argmin(np.abs(ts - s)))][1].save(out / "image_2" / f"{i:06d}.jpg", quality=92)
    tr = lidar_to_optical(tf["lidar_top"], tf["camera_front"])
    p2 = np.c_[k_cam, np.zeros(3)]
    fmt = lambda a: " ".join(f"{x:.9e}" for x in a.ravel())
    (out / "calib.txt").write_text(f"P2: {fmt(p2)}\nTr: {fmt(tr)}\n")
    return len(scans)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bag", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--lidar", default="/carla/ego/lidar/points")
    ap.add_argument("--camera", default="/carla/ego/camera/front/image")
    ap.add_argument("--odom", default="/carla/ego/ground_truth/odom")
    a = ap.parse_args(argv)
    print(extract(a.bag, a.out, a.lidar, a.camera, a.odom), "scans")


if __name__ == "__main__":
    main()
