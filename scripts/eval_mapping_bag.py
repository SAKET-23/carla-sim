"""Replay the local mapping on a recorded bag and score it against a static grid from the semantic LiDAR.

    uv run python scripts/eval_mapping_bag.py --bag PATH --out DIR [--mount-z 1.9]

Inputs: /carla/ego/lidar/points (feeds the VoxelGrid), /carla/ego/lidar_semantic/points (object_tag per point: the
static grid keeps the tags in configs/mapping.yaml `static_tags`, actor tags are dropped), /carla/ego/ground_truth/odom.
Clouds are taken as aligned with base_link and mounted `--mount-z` above the ego origin (shortcut: no rig file).
Every `--every`-th scan after a 2 s warm-up it scores, within `--radius` m of the ego:
  occupancy IoU of the grid's occupied cells (any z) against the static cells seen so far (bar >= 0.7),
  ghost ratio = occupied cells with no static cell within one cell of them (bar < 2 %),
  blocked: the costmap is lethal on the ego's own path of the next 20 m (overpass and tunnel must stay drivable).
Writes DIR/mapping.json and mapping.md.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import detect_bag as db

from hybrid_av.config import load_dataclass
from hybrid_av.mapping.config import MappingConfig
from hybrid_av.mapping.costmap import INSCRIBED, build_costmap
from hybrid_av.mapping.voxel_grid import VoxelGrid

LIDAR, SEM, EGO = db.LIDAR, "/carla/ego/lidar_semantic/points", "/carla/ego/ground_truth/odom"
IOU_BAR, GHOST_BAR, WARMUP_S, AHEAD_M = 0.7, 0.02, 2.0, 20.0


def cells(xy, res) -> set:
    return set(map(tuple, np.floor(np.asarray(xy, float).reshape(-1, 2) / res).astype(int).tolist()))


def static_cells(points_xyz, tags, static_tags, res) -> set:
    """Cells holding at least one point whose semantic tag is static."""
    keep = np.isin(np.asarray(tags), list(static_tags))
    return cells(np.asarray(points_xyz)[keep][:, :2], res)


def _near(ego_xy, res, radius):
    r = radius / res
    return lambda c: math.hypot(c[0] + 0.5 - ego_xy[0] / res, c[1] + 0.5 - ego_xy[1] / res) <= r


def occupancy_iou(map_cells, static, ego_xy, radius, res=0.2) -> float:
    near = _near(ego_xy, res, radius)
    m, s = {c for c in map_cells if near(c)}, {c for c in static if near(c)}
    return len(m & s) / len(m | s) if m | s else 0.0


def ghost_ratio(map_cells, static) -> float:
    ghosts = sum(
        not any((x + i, y + j) in static for i in (-1, 0, 1) for j in (-1, 0, 1)) for x, y in map_cells
    )
    return ghosts / len(map_cells) if map_cells else 0.0


def _to_odom(pts, pose, mount_z):
    x, y, z, psi = pose
    c, s = math.cos(psi), math.sin(psi)
    return np.column_stack(
        [x + c * pts[:, 0] - s * pts[:, 1], y + s * pts[:, 0] + c * pts[:, 1], z + mount_z + pts[:, 2]]
    )


def load_scans(read):
    msgs = {LIDAR: {}, SEM: {}, EGO: {}}
    for topic, _, m in read(set(msgs)):
        msgs[topic][db.stamp_ns(m)] = m
    keys = sorted(msgs[LIDAR].keys() & msgs[EGO].keys())
    pose = lambda m: (m.pose.pose.position.x, m.pose.pose.position.y, m.pose.pose.position.z,
                      2 * math.atan2(m.pose.pose.orientation.z, m.pose.pose.orientation.w))  # fmt: skip
    return [(k * 1e-9, pose(msgs[EGO][k]), msgs[LIDAR][k], msgs[SEM].get(k)) for k in keys]


def replay(scans, cfg: MappingConfig, mount_z, every=10, radius=30.0) -> dict:
    g = VoxelGrid(cfg.size_xyz, cfg.res, cfg.origin_z, cfg.l_occ, cfg.l_free, cfg.l_min, cfg.l_max, cfg.decay)
    static: set = set()
    rows = []
    path = np.array([p[:2] for _, p, _, _ in scans])
    for n, (t, pose, cloud, sem) in enumerate(scans):
        g.scroll((pose[0], pose[1], pose[2]))
        pts = _to_odom(db.cloud_xyzi(cloud)[:, :3], pose, mount_z)
        g.update(pts, (pose[0], pose[1], pose[2] + mount_z))
        if sem is not None:
            c = db.cloud_array(sem)
            xyz = _to_odom(np.column_stack([c["x"], c["y"], c["z"]]), pose, mount_z)
            static |= static_cells(xyz, c["object_tag"], cfg.static_tags, cfg.res)
        if t - scans[0][0] < WARMUP_S or n % every:
            continue
        ix, iy = np.nonzero(g.occupied(cfg.occ_threshold).any(2))
        occ = {(int(a) + g._i0[0], int(b) + g._i0[1]) for a, b in zip(ix, iy, strict=True)}
        ahead = path[n:][np.cumsum(np.r_[0, np.hypot(*np.diff(path[n:], axis=0).T)]) <= AHEAD_M]
        nx, ny, _ = g._n
        cm = build_costmap(g, np.full((nx, ny), np.nan), None, np.zeros((nx, ny), bool), h_lo=cfg.h_lo, h_hi=cfg.h_hi,
                           r_inscribed=cfg.r_inscribed, r_inflate=cfg.r_inflate, k=cfg.k, ego_ground_z=pose[2])  # fmt: skip
        rc = np.floor((ahead[:, ::-1] - cm.origin[::-1]) / cm.res).astype(int)
        ok = (rc >= 0).all(1) & (rc < cm.cost.shape).all(1)
        blocked = bool((cm.cost[rc[ok, 0], rc[ok, 1]] >= INSCRIBED).any())
        rows.append(
            (occupancy_iou(occ, static, pose[:2], radius, cfg.res), ghost_ratio(occ, static), blocked)
        )
    if not rows:
        raise SystemExit("no scan left to score after the warm-up")
    iou, gh, bl = (np.array(c) for c in zip(*rows, strict=True))
    return {"scans": len(scans), "scored": len(rows), "iou_mean": float(iou.mean()), "iou_min": float(iou.min()),
            "ghost_ratio": float(gh.mean()), "blocked_frac": float(bl.mean()), "static_cells": len(static)}  # fmt: skip


def table(res) -> str:
    rows = [("IoU within 30 m (mean)", f"{res['iou_mean']:.3f}", f">= {IOU_BAR}", res["iou_mean"] >= IOU_BAR),
            ("ghost ratio (mean)", f"{res['ghost_ratio']:.4f}", f"< {GHOST_BAR}", res["ghost_ratio"] < GHOST_BAR),
            ("path blocked (fraction of scored scans)", f"{res['blocked_frac']:.3f}", "== 0", res["blocked_frac"] == 0)]  # fmt: skip
    return "\n".join([f"# Mapping replay, {res['scored']} of {res['scans']} scans scored", "",
                      "| Metric | Measured | Bar | Outcome |", "|---|---|---|---|",
                      *(f"| {a} | {b} | {c} | {'PASSED' if ok else 'FAILED'} |" for a, b, c, ok in rows), ""])  # fmt: skip


def main(argv=None, read=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--bag", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--mount-z", type=float, default=1.9)
    ap.add_argument("--every", type=int, default=10)
    ap.add_argument("--config", type=Path, default=db.ROOT / "configs/mapping.yaml")
    a = ap.parse_args(argv)
    scans = load_scans(read or (lambda topics: db.read_bag(a.bag, topics)))
    res = replay(scans, load_dataclass(MappingConfig, a.config), a.mount_z, a.every)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "mapping.json").write_text(json.dumps(res, indent=1))
    (a.out / "mapping.md").write_text(table(res))
    print(table(res))
    return res


if __name__ == "__main__":
    main()
