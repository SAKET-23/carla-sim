"""Offline map building: accumulate scans with poses, voxel downsample, and map-quality metrics (Chamfer, IoU)."""

from __future__ import annotations

import datetime
import hashlib
import json
import subprocess
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Literal

import numpy as np
from scipy.spatial import cKDTree

from hybrid_av.mapping.dynamic import points_in_boxes

BLOCK = 16.0  # m, voxel-hash block edge
DYNAMIC_SPEED = 0.5  # m/s: an actor faster than this is moving (M2-C2)


def accumulate(
    scans: Iterable[np.ndarray],
    poses: Sequence[np.ndarray],
    keep: Callable[[int, np.ndarray], np.ndarray] | None = None,
) -> np.ndarray:
    """(M, 4) map-frame cloud. scans (N, 4) x y z intensity in the sensor frame, poses 4x4 sensor-to-map;
    keep(i, points_map) returns a bool mask over scan i's map-frame points."""
    out = []
    for i, (s, T) in enumerate(zip(scans, poses, strict=True)):
        s = np.asarray(s, np.float64).reshape(-1, 4)
        T = np.asarray(T, np.float64)
        p = np.c_[s[:, :3] @ T[:3, :3].T + T[:3, 3], s[:, 3]]
        out.append(p if keep is None else p[np.asarray(keep(i, p), bool)])
    return np.vstack(out) if out else np.zeros((0, 4))


def voxel_downsample(points: np.ndarray, res: float = 0.2) -> np.ndarray:
    """One point per voxel: centroid of xyz, mean of the remaining columns. Output is voxel-key sorted (deterministic)."""
    p = np.asarray(points, np.float64)
    if not len(p):
        return p.reshape(0, p.shape[-1] if p.ndim == 2 else 4)
    key = np.floor(p[:, :3] / res).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    n = inv.max() + 1
    cnt = np.bincount(inv, minlength=n)
    return np.stack([np.bincount(inv, p[:, c], n) / cnt for c in range(p.shape[1])], axis=1)


def chamfer(a: np.ndarray, b: np.ndarray, *, directed: bool = False) -> float:
    """Mean of the two directed mean nearest-neighbour distances (a to b only if `directed`)."""
    a, b = np.asarray(a)[:, :3], np.asarray(b)[:, :3]
    ab = cKDTree(b).query(a)[0].mean()
    return float(ab if directed else (ab + cKDTree(a).query(b)[0].mean()) / 2)


def occupancy_iou(a: np.ndarray, b: np.ndarray, res: float = 0.2) -> float:
    """Intersection over union of the occupied-voxel sets."""

    def vox(p):
        return set(map(tuple, np.floor(np.asarray(p)[:, :3] / res).astype(np.int64)))

    va, vb = vox(a), vox(b)
    return len(va & vb) / len(va | vb) if va | vb else 1.0


def umeyama_se3_align(est_poses: np.ndarray, gt_poses: np.ndarray) -> np.ndarray:
    """4x4 rigid transform (no scale) taking estimated positions onto ground truth. Inputs (N, 3) or (N, 4, 4)."""
    e, g = (np.asarray(x, np.float64) for x in (est_poses, gt_poses))
    e = e[:, :3, 3] if e.ndim == 3 else e
    g = g[:, :3, 3] if g.ndim == 3 else g
    me, mg = e.mean(0), g.mean(0)
    U, _, Vt = np.linalg.svd((g - mg).T @ (e - me))
    S = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ S @ Vt
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, mg - R @ me
    return T


class MapLeakError(RuntimeError):
    """The bag to localise on was used to build the map."""


@dataclass
class MapData:
    points: np.ndarray  # (N, 4) float32 x y z intensity, map frame, file order
    normals: np.ndarray  # (N, 3) float16
    meta: dict
    drivable: dict
    index: dict  # (block_x, block_y) -> (start, end) into `order`
    order: np.ndarray  # point ids sorted by block


# ---- frames: the map frame is CARLA world with y flipped about `origin` (as lidar_to_lib flips sensor y) ----
def world_to_map(p: np.ndarray, origin: Sequence[float]) -> np.ndarray:
    out = np.array(p, np.float64)
    out[..., 0] -= origin[0]
    out[..., 1] = -(out[..., 1] - origin[1])
    return out


def map_to_world(p: np.ndarray, origin: Sequence[float]) -> np.ndarray:
    out = np.array(p, np.float64)
    out[..., 0] += origin[0]
    out[..., 1] = origin[1] - out[..., 1]
    return out


# ---- dynamic removal ----
def remove_dynamic(
    points: np.ndarray,
    scans: Sequence[np.ndarray],
    poses: Sequence[np.ndarray],
    method: Literal["labels", "tracks", "dufomap"],
    *,
    radius: float = 0.05,
    **kw,
) -> np.ndarray:
    """Drop the points of `points` (map frame) lying within `radius` of a scan point judged dynamic.

    labels: kw labels (per-scan (N,) object index, <0 = none) and speeds {object index: m/s}; moving if speed > 0.5.
    Parked props have no actor entry, so they count as static (M2-C2).
    tracks: kw tracks (per scan, ObjectStates in the map frame at that scan's stamp), inflate (m, default 0.3):
    reuses mapping.dynamic.points_in_boxes.
    """
    if method == "dufomap":
        try:
            import dufomap  # noqa: F401  # x86-64 wheel only
        except ImportError as e:
            raise RuntimeError("dufomap has only linux/amd64 wheels: run in the amd64 container") from e
        raise NotImplementedError("dufomap call path is unverified (plan: speed unverified under emulation)")
    dyn = []
    for i, (s, T) in enumerate(zip(scans, poses, strict=True)):
        s = np.asarray(s, np.float64).reshape(-1, 4)
        pm = s[:, :3] @ np.asarray(T)[:3, :3].T + np.asarray(T)[:3, 3]
        if method == "labels":
            fast = {k for k, v in kw["speeds"].items() if v > DYNAMIC_SPEED}
            m = np.isin(kw["labels"][i], list(fast))
        elif method == "tracks":
            m = points_in_boxes(pm, kw["tracks"][i], kw.get("inflate", 0.3))
        else:
            raise ValueError(method)
        dyn.append(pm[m])
    dyn = np.vstack(dyn) if dyn else np.zeros((0, 3))
    if not len(dyn):
        return points
    hit = cKDTree(dyn).query(points[:, :3], distance_upper_bound=radius)[0] < np.inf
    return points[~hit]


def build_cloud(scans, poses, *, removal="none", res: float = 0.2, **kw) -> np.ndarray:
    """accumulate, remove dynamic points (labels/tracks/dufomap), downsample. Deterministic for equal inputs."""
    raw = accumulate(scans, poses)
    if removal != "none":
        raw = remove_dynamic(raw, scans, poses, removal, **kw)
    return voxel_downsample(raw, res)


# ---- products ----
def build_drivable(ground_points: np.ndarray, lane_polygons: Sequence[np.ndarray], res: float = 0.2) -> dict:
    """0.2 m raster [iy, ix]: a cell is drivable if it holds a ground point and its centre is in a lane polygon
    (any ground cell if no polygons are given)."""
    from matplotlib.path import Path as MplPath

    g = np.asarray(ground_points, np.float64)[:, :2]
    lo = np.floor(g.min(0) / res) * res
    ij = np.floor((g - lo) / res).astype(int)
    raster = np.zeros((ij[:, 1].max() + 1, ij[:, 0].max() + 1), np.uint8)
    raster[ij[:, 1], ij[:, 0]] = 1
    if len(lane_polygons):
        iy, ix = np.indices(raster.shape)
        centres = np.c_[lo[0] + (ix.ravel() + 0.5) * res, lo[1] + (iy.ravel() + 0.5) * res]
        inside = np.zeros(len(centres), bool)
        for poly in lane_polygons:
            inside |= MplPath(np.asarray(poly)[:, :2]).contains_points(centres)
        raster &= inside.reshape(raster.shape).astype(np.uint8)
    return {"raster": raster, "origin": lo, "res": np.float64(res)}


def build_blocks(cloud: np.ndarray, block: float = BLOCK, res: float = 0.2) -> dict:
    """16 m blocks of 0.2 m xy log-odds cells (occupied = 0.85). shortcut: 2D cells, not 3D; upgrade if a planner needs height."""
    xy = np.asarray(cloud)[:, :2]
    ids = np.floor(xy / block).astype(np.int32)
    uid, inv = np.unique(ids, axis=0, return_inverse=True)
    n = round(block / res)
    lo = np.floor((xy - ids * block) / res).astype(int).clip(0, n - 1)
    lod = np.zeros((len(uid), n, n), np.float16)
    lod[inv.ravel(), lo[:, 1], lo[:, 0]] = 0.85
    return {"ids": uid, "logodds": lod}


def _normals(pts: np.ndarray, k: int = 10) -> np.ndarray:
    p = pts[:, :3].astype(np.float64)
    if len(p) < 3:
        return np.tile([0.0, 0.0, 1.0], (len(p), 1))
    idx = cKDTree(p).query(p, k=min(k, len(p)))[1]
    d = p[idx] - p[idx].mean(1, keepdims=True)
    n = np.linalg.eigh(np.einsum("nki,nkj->nij", d, d))[1][:, :, 0]
    sgn = np.where(np.abs(n[:, 2]) > 1e-6, np.sign(n[:, 2]), np.sign(n[:, 0]))
    return n * np.where(sgn == 0, 1.0, sgn)[:, None]


def _write_pcd(path: Path, pts: np.ndarray) -> None:
    pts = np.ascontiguousarray(pts, np.float32)
    head = (
        "# .PCD v0.7\nVERSION 0.7\nFIELDS x y z intensity\nSIZE 4 4 4 4\nTYPE F F F F\nCOUNT 1 1 1 1\n"
        f"WIDTH {len(pts)}\nHEIGHT 1\nVIEWPOINT 0 0 0 1 0 0 0\nPOINTS {len(pts)}\nDATA binary\n"
    )
    path.write_bytes(head.encode() + pts.tobytes())


def _read_pcd(path: Path) -> np.ndarray:
    raw = path.read_bytes()
    end = raw.index(b"DATA binary\n") + len(b"DATA binary\n")
    return np.frombuffer(raw[end:], "<f4").reshape(-1, 4).copy()


def save_map(town_dir: Path, cloud: np.ndarray, blocks: dict, drivable: dict, meta: dict) -> None:
    town_dir = Path(town_dir)
    town_dir.mkdir(parents=True, exist_ok=True)
    cloud = np.asarray(cloud, np.float32)
    _write_pcd(town_dir / "cloud.pcd", cloud)
    np.savez(town_dir / "cloud_normals.npz", normals=_normals(cloud).astype(np.float16))
    np.savez(town_dir / "blocks.npz", **blocks)
    np.savez(town_dir / "drivable.npz", **drivable)
    (town_dir / "meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")


def load_map(town_dir: Path) -> MapData:
    d = Path(town_dir)
    pts = _read_pcd(d / "cloud.pcd")
    ids = np.floor(pts[:, :2] / BLOCK).astype(np.int64)
    order = np.lexsort((ids[:, 1], ids[:, 0]))
    sid = ids[order]
    cut = np.r_[0, np.flatnonzero((sid[1:] != sid[:-1]).any(1)) + 1, len(sid)]
    index = {(int(sid[a, 0]), int(sid[a, 1])): (int(a), int(b)) for a, b in pairwise(cut) if b > a}
    with np.load(d / "cloud_normals.npz") as z, np.load(d / "drivable.npz") as dr:
        normals, drivable = z["normals"], {k: dr[k] for k in dr.files}
    return MapData(pts, normals, json.loads((d / "meta.json").read_text()), drivable, index, order)


def crop(map_data: MapData, center_xy: tuple[float, float], radius: float) -> np.ndarray:
    """(M, 4) points within `radius` of center_xy; visits only the voxel-hash blocks the disc touches."""
    cx, cy = center_xy
    ids = []
    for bx in range(int(np.floor((cx - radius) / BLOCK)), int(np.floor((cx + radius) / BLOCK)) + 1):
        for by in range(int(np.floor((cy - radius) / BLOCK)), int(np.floor((cy + radius) / BLOCK)) + 1):
            if (bx, by) in map_data.index:
                a, b = map_data.index[(bx, by)]
                ids.append(map_data.order[a:b])
    if not ids:
        return np.zeros((0, 4), np.float32)
    p = map_data.points[np.concatenate(ids)]
    return p[(p[:, 0] - cx) ** 2 + (p[:, 1] - cy) ** 2 <= radius * radius]


def check_map_quality(cloud: np.ndarray, *, slice_res: float = 0.1) -> dict:
    """Double-wall check on a horizontal slice 0.5 to 2.5 m above the ground (5th height percentile).

    Per 0.6 m neighbourhood of the slice, a line-like cluster (long axis std > 2x the short one) whose short-axis std
    exceeds 8 cm is a wall seen twice (a single wall's thickness is sensor noise, about 1 cm). score = fraction of
    line-like neighbourhoods that are thick; flagged above 0.1.
    """
    p = np.asarray(cloud, np.float64)[:, :3]
    z0 = np.percentile(p[:, 2], 5)
    sl = p[(p[:, 2] > z0 + 0.5) & (p[:, 2] < z0 + 2.5), :2]
    if len(sl) < 10:
        return {"double_wall": False, "score": 0.0}
    xy = voxel_downsample(np.c_[sl, np.zeros(len(sl))], slice_res)[:, :2]
    tree = cKDTree(xy)
    centres = xy[:: max(1, len(xy) // 3000)]
    line = thick = 0
    for nb in tree.query_ball_point(centres, 0.6):
        if len(nb) < 8:
            continue
        ev = np.linalg.eigvalsh(np.cov(xy[nb].T))
        long_s, short_s = np.sqrt(ev[1]), np.sqrt(max(ev[0], 0.0))
        if long_s > 2 * short_s and long_s > 0.2:
            line += 1
            thick += short_s > 0.08
    score = thick / line if line else 0.0
    return {"double_wall": bool(score > 0.1), "score": float(score)}


# ---- provenance ----
def bag_digest(bag_dir: Path) -> str:
    """SHA-256 over the (relative path, file SHA-256) pairs of the bag's files, bag_meta.json excluded."""
    bag_dir = Path(bag_dir)
    h = hashlib.sha256()
    for f in sorted(p for p in bag_dir.rglob("*") if p.is_file() and p.name != "bag_meta.json"):
        h.update(f.relative_to(bag_dir).as_posix().encode() + hashlib.sha256(f.read_bytes()).digest())
    return h.hexdigest()


def _sequence(bag_dir: Path) -> str | None:
    f = Path(bag_dir) / "bag_meta.json"
    return json.loads(f.read_text()).get("sequence") if f.is_file() else None


def make_meta(
    town: str,
    origin: Sequence[float],
    pose_source: str,
    removal: str,
    bag_dirs: Iterable[Path],
    params: dict,
    *,
    repo: Path | None = None,
) -> dict:
    try:
        git = subprocess.run(
            ["git", "-C", str(repo or Path(__file__).parent), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        git = "unknown"
    return {
        "town": town,
        "frame": "map",
        "origin": [float(origin[0]), float(origin[1])],
        "y_flip": True,
        "resolution": 0.2,
        "pose_source": pose_source,
        "removal": removal,
        "sources": [
            {"bag": Path(b).name, "sequence": _sequence(b), "sha256": bag_digest(b)} for b in bag_dirs
        ],
        "git_hash": git,
        "parameters": params,
        "build_date": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def assert_not_source(map_dir: Path, bag_dir: Path) -> None:
    """Raise MapLeakError if the bag's digest or its bag_meta.json sequence name is one of the map's sources."""
    srcs = json.loads((Path(map_dir) / "meta.json").read_text())["sources"]
    digest, seq = bag_digest(bag_dir), _sequence(bag_dir)
    for s in srcs:
        if s["sha256"] == digest or (seq is not None and s["sequence"] == seq):
            raise MapLeakError(f"{Path(bag_dir).name} is a source of {Path(map_dir).name} (bag {s['bag']})")
