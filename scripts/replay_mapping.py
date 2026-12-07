"""Replay a bag through mapping_node and compare its /map/costmap with the library's MappingCore (M1-E6).

    python scripts/replay_mapping.py --bag PATH --out DIR [--config configs/mapping.yaml] [--rig RIG.yaml]

Needs ROS (Humble container): starts `mapping_node` on the bag via scripts/replay_bag.py (the bag must hold the node's
inputs: /carla/ego/lidar/points, /localization/ego_state, /perception/tracks3d and the radar clouds; a converted KITTI
bag needs them remapped or added empty). The library side runs MappingCore on the same clouds and ego poses with no
tracks and no radar, so it equals the node only on a bag whose tracks and radar are empty.
Writes DIR/costmap.npy (frames, H, W int8, the node's /map/costmap), DIR/lib_costmap.npy (same stamps, library),
DIR/stamps_ns.npy and DIR/result.json (max_abs_diff over common stamps; pass = equal within --tol, default 0).
Pairing is by header stamp; the node drops frames when a peer is late, so only common stamps are compared.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "ros2_ws/src/hybrid_av_nodes"))  # pure node modules (convert, mapping_core)
LIDAR, EGO, COSTMAP = "/carla/ego/lidar/points", "/localization/ego_state", "/map/costmap"


def library_costmaps(scans, cfg, rig=None) -> list[tuple[int, np.ndarray]]:
    """scans: (stamp_ns, points (N, >=3) in the lidar frame, EgoState in odom). Returns (stamp_ns, int8 grid)."""
    from hybrid_av_nodes import convert as C
    from hybrid_av_nodes.mapping_core import MappingCore
    from hybrid_av_nodes.rig import lidar_to_base, load_rig

    mount = next(t for _, c, t in load_rig(rig).static_transforms if c == "lidar_top") if rig else None
    core = MappingCore(cfg, mount or (0.0, 0.0, 0.0), {})
    out = []
    for stamp, pts, ego in scans:
        p = lidar_to_base(pts, mount) if mount is not None else pts
        cm = core.step(p, ego, [], [], stamp * 1e-9).costmap
        out.append((stamp, C.occupancy_data(cm.cost, cm.z_min)))
    return out


def compare(node, lib, tol=0) -> dict:
    """node, lib: lists of (stamp_ns, grid). Frames are paired by stamp."""
    b = dict(lib)
    diffs = [
        int(np.abs(g.astype(int) - b[k].astype(int)).max()) if g.shape == b[k].shape else 127
        for k, g in node
        if k in b
    ]
    worst = max(diffs, default=None)
    return {"n_node": len(node), "n_lib": len(lib), "n_common": len(diffs), "max_abs_diff": worst,
            "pass": bool(diffs) and worst <= tol}  # fmt: skip


def read_node_costmaps(bag: Path) -> list[tuple[int, np.ndarray]]:
    import detect_bag as db

    return [
        (db.stamp_ns(m), np.asarray(m.data, np.int8).reshape(m.info.height, m.info.width))
        for _, _, m in db.read_bag(str(bag), {COSTMAP})
    ]


def read_scans(bag: Path):
    import detect_bag as db
    from hybrid_av_nodes import convert as C

    msgs = {LIDAR: {}, EGO: {}}
    for topic, _, m in db.read_bag(str(bag), set(msgs)):
        msgs[topic][db.stamp_ns(m)] = m
    unwrap = C.HeadingUnwrapper()
    for k in sorted(msgs[LIDAR].keys() & msgs[EGO].keys()):
        yield k, db.cloud_xyzi(msgs[LIDAR][k])[:, :3], C.ego_from_odometry(msgs[EGO][k], unwrap)


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--bag", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="new directory")
    ap.add_argument("--config", type=Path, default=ROOT / "configs/mapping.yaml")
    ap.add_argument("--rig", default="", help="rig yaml for the lidar mount; empty: identity mount")
    ap.add_argument("--tol", type=int, default=0, help="allowed max |node - library| in OccupancyGrid counts")
    ap.add_argument("--rate", default="1.0")
    a = ap.parse_args(argv)
    from hybrid_av.config import load_dataclass
    from hybrid_av.mapping.config import MappingConfig

    consumer = "ros2 run hybrid_av_nodes mapping_node --ros-args -p config:=" + str(a.config)
    if a.rig:
        consumer += f" -p rig:={a.rig}"
    a.out.mkdir(parents=True, exist_ok=False)
    subprocess.run(
        [sys.executable, str(ROOT / "scripts/replay_bag.py"), "--bag", str(a.bag), "--consumers", consumer,
         "--record-topics", COSTMAP, "--out", str(a.out / "node"), "--rate", a.rate],
        check=True,
    )  # fmt: skip
    node = read_node_costmaps(a.out / "node/bag")
    cfg = load_dataclass(MappingConfig, a.config)
    lib = dict(library_costmaps(read_scans(a.bag), cfg, a.rig or None))
    node = [(k, g) for k, g in node if k in lib]  # same stamps, same order, in both files
    lib_list = [(k, lib[k]) for k, _ in node]
    res = compare(node, list(lib.items()), a.tol)
    np.save(a.out / "stamps_ns.npy", np.array([k for k, _ in node], np.int64))
    np.save(a.out / "costmap.npy", np.stack([g for _, g in node]) if node else np.zeros((0,), np.int8))
    np.save(
        a.out / "lib_costmap.npy", np.stack([g for _, g in lib_list]) if node else np.zeros((0,), np.int8)
    )
    (a.out / "result.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res))
    return res


if __name__ == "__main__":
    main()
