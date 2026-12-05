"""build_map.py --bag PATH --poses TUM --out maps/<town> --removal {none,labels,tracks,dufomap}

Accumulates every PointCloud2 of the bag at its TUM pose (sensor-to-map), voxel-downsamples to 0.2 m and writes the map files.
--removal labels|tracks|dufomap need per-scan labels or tracks that a bare bag does not carry: call remove_dynamic from Python.
"""

import argparse
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from hybrid_av.mapping.offline import (
    build_blocks,
    build_cloud,
    build_drivable,
    make_meta,
    save_map,
)


def read_scans(bag: Path, topic: str | None = None):
    """Yield (stamp s, (N, 4) float32 x y z intensity); intensity 0 when the cloud has only xyz."""
    from rosbags.highlevel import AnyReader

    with AnyReader([Path(bag)]) as r:
        cons = [
            c
            for c in r.connections
            if c.msgtype == "sensor_msgs/msg/PointCloud2" and topic in (None, c.topic)
        ]
        for con, t_ns, raw in r.messages(connections=cons):
            m = r.deserialize(raw, con.msgtype)
            f = np.frombuffer(m.data, "<f4").reshape(-1, m.point_step // 4)
            yield t_ns / 1e9, np.c_[f[:, :3], f[:, 3] if f.shape[1] > 3 else np.zeros(len(f))]


def tum_to_poses(tum: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(stamps, (N, 4, 4)) from TUM rows t x y z qx qy qz qw."""
    T = np.tile(np.eye(4), (len(tum), 1, 1))
    T[:, :3, :3] = Rotation.from_quat(tum[:, 4:8]).as_matrix()
    T[:, :3, 3] = tum[:, 1:4]
    return tum[:, 0], T


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bag", required=True, type=Path)
    ap.add_argument("--poses", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--removal", choices=["none", "labels", "tracks", "dufomap"], default="none")
    ap.add_argument("--topic")
    ap.add_argument("--res", type=float, default=0.2)
    ap.add_argument(
        "--origin", type=float, nargs=2, default=(0.0, 0.0), help="CARLA world x y of the map origin"
    )
    a = ap.parse_args(argv)
    if a.removal != "none":
        raise SystemExit(
            f"--removal {a.removal}: needs per-scan labels/tracks, use hybrid_av.mapping.offline"
        )
    t0 = time.time()
    stamps, poses = tum_to_poses(np.loadtxt(a.poses, ndmin=2))
    scans, used = [], []
    for t, s in read_scans(a.bag, a.topic):
        k = int(np.argmin(np.abs(stamps - t)))
        scans.append(s)
        used.append(poses[k])
    cloud = build_cloud(scans, used, res=a.res)
    meta = make_meta(a.out.name, a.origin, a.poses.name, a.removal, [a.bag], {"res": a.res})
    ground = cloud[cloud[:, 2] < np.percentile(cloud[:, 2], 5) + 0.2, :3]
    save_map(a.out, cloud, build_blocks(cloud), build_drivable(ground, []), meta)
    print(f"{len(cloud)} points in {time.time() - t0:.1f} s -> {a.out}")


if __name__ == "__main__":
    main()
