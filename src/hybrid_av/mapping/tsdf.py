"""TSDF reconstruction and mesh comparison (X4 A17).

Camera frames are optical (x right, y down, z forward); `poses` are T_map_cam (camera to map, 4x4). The RGB-D path is
a small numpy TSDF with surface-nets meshing (Open3D is not a dependency); the LiDAR path wraps vdbfusion, which has
Linux x86-64 wheels only, so it is pod-deferred. Meshes carry no consistent triangle winding.
"""

from collections.abc import Iterable, Sequence
from itertools import pairwise

import cv2
import numpy as np
from scipy.spatial import cKDTree

Mesh = tuple[np.ndarray, np.ndarray]  # vertices (V, 3) float32, faces (F, 3) int32
_EMPTY: Mesh = (np.zeros((0, 3), np.float32), np.zeros((0, 3), np.int32))
_CORNERS = np.array([(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)])
_EDGES = [
    (i, j) for i in range(8) for j in range(i + 1, 8) if int(np.abs(_CORNERS[i] - _CORNERS[j]).sum()) == 1
]  # the 12 cube edges


def integrate_lidar(
    scans: Iterable[np.ndarray], poses: Sequence[np.ndarray], voxel: float = 0.1, sdf_trunc: float = 0.3
) -> Mesh:
    """vdbfusion TSDF of LiDAR scans (N, 3 sensor frame) at poses T_map_sensor. Pod/amd64 only (lazy import)."""
    try:
        from vdbfusion import VDBVolume
    except ImportError as e:  # pragma: no cover - Mac
        raise ImportError("integrate_lidar needs vdbfusion (linux/amd64 wheels only; pod-deferred)") from e
    vol = VDBVolume(voxel, sdf_trunc, space_carving=True)
    for scan, T in zip(scans, poses, strict=True):
        vol.integrate(np.ascontiguousarray(scan, np.float64), np.ascontiguousarray(T, np.float64))
    v, f = vol.extract_triangle_mesh()
    return np.asarray(v, np.float32), np.asarray(f, np.int32)


def _surface_nets(tsdf: np.ndarray, valid: np.ndarray, origin: np.ndarray, voxel: float) -> Mesh:
    """Zero level set of `tsdf` on voxels where `valid`: one vertex per sign-changing cell, one quad per crossed edge."""
    n = np.array(tsdf.shape) - 1
    if (n < 1).any():
        return _EMPTY
    sl = lambda c: (slice(c[0], c[0] + n[0]), slice(c[1], c[1] + n[1]), slice(c[2], c[2] + n[2]))
    val = [tsdf[sl(c)] for c in _CORNERS]
    ok = np.logical_and.reduce([valid[sl(c)] for c in _CORNERS])
    acc, cnt = np.zeros((*n, 3)), np.zeros(tuple(n))
    for i, j in _EDGES:
        cross = ok & ((val[i] < 0) != (val[j] < 0))
        t = np.where(cross, val[i] / np.where(cross, val[i] - val[j], 1.0), 0.0)
        acc += cross[..., None] * (_CORNERS[i] + t[..., None] * (_CORNERS[j] - _CORNERS[i]))
        cnt += cross
    active = cnt > 0
    if not active.any():
        return _EMPTY
    idx = np.full(tuple(n), -1, np.int64)
    idx[active] = np.arange(active.sum())
    cells = np.argwhere(active)
    verts = (cells + acc[active] / cnt[active][:, None]) * voxel + origin
    faces = []
    for ax in range(3):  # voxel edges along `ax`: the four cells around it form a quad
        a, b = [k for k in range(3) if k != ax]
        lo, hi = [slice(None)] * 3, [slice(None)] * 3
        lo[ax], hi[ax] = slice(0, -1), slice(1, None)
        cross = valid[tuple(lo)] & valid[tuple(hi)] & ((tsdf[tuple(lo)] < 0) != (tsdf[tuple(hi)] < 0))
        e = np.argwhere(cross)
        e = e[
            (e[:, a] >= 1) & (e[:, a] < n[a] + 0) & (e[:, b] >= 1) & (e[:, b] < n[b] + 0) & (e[:, ax] < n[ax])
        ]
        quad = []
        for da, db in ((-1, -1), (0, -1), (0, 0), (-1, 0)):
            c = e.copy()
            c[:, a] += da
            c[:, b] += db
            quad.append(idx[c[:, 0], c[:, 1], c[:, 2]])
        quad = np.stack(quad, 1)
        quad = quad[(quad >= 0).all(1)]
        faces += [quad[:, [0, 1, 2]], quad[:, [0, 2, 3]]]
    f = np.concatenate(faces) if faces else np.zeros((0, 3))
    return verts.astype(np.float32), f.astype(np.int32)


def _integrate_open3d(depth, K, poses, voxel, sdf_trunc, depth_max) -> Mesh:
    try:
        import open3d as o3d
    except ImportError as e:
        raise ImportError("backend='open3d' needs open3d (uv sync --extra o3d)") from e
    H, W = depth[0].shape
    intr = o3d.camera.PinholeCameraIntrinsic(W, H, K[0, 0], K[1, 1], K[0, 2], K[1, 2])
    vol = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel, sdf_trunc, o3d.pipelines.integration.TSDFVolumeColorType.NoColor
    )
    grey = o3d.geometry.Image(np.zeros((H, W), np.uint8))
    for d, T in zip(depth, poses, strict=True):
        d = np.ascontiguousarray(np.where(np.isfinite(d), d, 0.0), np.float32)
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            grey, o3d.geometry.Image(d), 1.0, depth_max, convert_rgb_to_intensity=False
        )
        vol.integrate(rgbd, intr, np.linalg.inv(T))
    m = vol.extract_triangle_mesh()
    return np.asarray(m.vertices, np.float32), np.asarray(m.triangles, np.int32)


def integrate_rgbd(
    rgb,
    depth,
    K: np.ndarray,
    poses: Sequence[np.ndarray],
    voxel: float = 0.05,
    sdf_trunc: float = 0.15,
    depth_max: float = 30.0,
    backend: str = "numpy",
) -> Mesh:
    """TSDF mesh of depth images (m, H x W each; 0 or NaN = no return; beyond `depth_max` ignored). `rgb` is accepted
    for interface symmetry: geometry only (colour a mesh with `colour_vertices`). `backend` is "numpy" (default) or
    "open3d" (optional extra `o3d`; ScalableTSDFVolume, same voxel and truncation)."""
    K = np.asarray(K, float)
    if backend == "open3d":
        return _integrate_open3d(depth, K, poses, voxel, sdf_trunc, depth_max)
    if backend != "numpy":
        raise ValueError(f"unknown backend {backend!r}")
    H, W = depth[0].shape
    pts = []
    uu, vv = np.meshgrid(np.arange(0, W, 8), np.arange(0, H, 8))
    for d, T in zip(depth, poses, strict=True):
        z = d[vv, uu]
        m = np.isfinite(z) & (z > 0) & (z <= depth_max)
        p = np.stack([(uu - K[0, 2]) / K[0, 0] * z, (vv - K[1, 2]) / K[1, 1] * z, z], -1)[m]
        pts.append(p @ T[:3, :3].T + T[:3, 3])
    pts = np.concatenate(pts) if pts else np.zeros((0, 3))
    if not len(pts):
        return _EMPTY
    origin = pts.min(0) - sdf_trunc - voxel
    shape = np.ceil((pts.max(0) + sdf_trunc + voxel - origin) / voxel).astype(int) + 1
    tsdf, wsum = np.zeros(shape, np.float32), np.zeros(shape, np.float32)
    for d, T in zip(depth, poses, strict=True):
        d = np.where(np.isfinite(d), d, 0.0)
        # frustum slab: the sub-box of the volume around this frame's own points keeps the cost per frame small
        z = d[d > 0]
        z = z[z <= depth_max]
        if not len(z):
            continue
        ij = np.stack(np.meshgrid(np.arange(0, W, 4), np.arange(0, H, 4)), -1).reshape(-1, 2)
        zz = d[ij[:, 1], ij[:, 0]]
        m = (zz > 0) & (zz <= depth_max)
        p = np.stack(
            [(ij[m, 0] - K[0, 2]) / K[0, 0] * zz[m], (ij[m, 1] - K[1, 2]) / K[1, 1] * zz[m], zz[m]], -1
        )
        p = p @ T[:3, :3].T + T[:3, 3]
        lo = np.maximum(np.floor((p.min(0) - sdf_trunc - origin) / voxel).astype(int) - 1, 0)
        hi = np.minimum(np.ceil((p.max(0) + sdf_trunc - origin) / voxel).astype(int) + 2, shape)
        g = np.stack(
            np.meshgrid(*[np.arange(l_, h_) for l_, h_ in zip(lo, hi, strict=True)], indexing="ij"), -1
        )
        c = (g * voxel + origin) @ T[:3, :3] - T[:3, :3].T @ T[:3, 3]  # voxel centres in the camera frame
        u = np.round(c[..., 0] / np.maximum(c[..., 2], 1e-6) * K[0, 0] + K[0, 2]).astype(int)
        v = np.round(c[..., 1] / np.maximum(c[..., 2], 1e-6) * K[1, 1] + K[1, 2]).astype(int)
        inside = (c[..., 2] > 0) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        dv = np.where(inside, d[np.clip(v, 0, H - 1), np.clip(u, 0, W - 1)], 0.0)
        sdf = dv - c[..., 2]
        use = inside & (dv > 0) & (dv <= depth_max) & (sdf >= -sdf_trunc)
        s = np.clip(sdf / sdf_trunc, -1.0, 1.0)
        box = (slice(lo[0], hi[0]), slice(lo[1], hi[1]), slice(lo[2], hi[2]))
        w = wsum[box]
        tsdf[box] = np.where(use, (tsdf[box] * w + s) / (w + 1), tsdf[box])
        wsum[box] = w + use
    return _surface_nets(tsdf, wsum > 0, origin, voxel)


def stereo_depth(
    left: np.ndarray, right: np.ndarray, fx: float, baseline: float, max_disp: int = 64
) -> np.ndarray:
    """Offline SGBM depth (m) from a rectified grey pair; 0 where no disparity."""
    sgbm = cv2.StereoSGBM_create(0, max_disp, 7, P1=8 * 49, P2=32 * 49, uniquenessRatio=5)
    disp = sgbm.compute(left, right).astype(np.float32) / 16.0
    return np.where(disp > 0.5, fx * baseline / np.maximum(disp, 0.5), 0.0)


def _samples(mesh: Mesh, n: int = 4) -> np.ndarray:
    """Points on the surface: barycentric grid of n subdivisions per triangle."""
    v, f = mesh
    if not len(f):
        return np.asarray(v, float)
    bary = [(i / n, j / n, (n - i - j) / n) for i in range(n + 1) for j in range(n + 1 - i)]
    w = np.array(bary)  # (S, 3)
    return np.einsum("sk,fkd->fsd", w, v[f].astype(float)).reshape(-1, 3)


def mesh_to_cloud_distance(mesh: Mesh, cloud: np.ndarray) -> np.ndarray:
    """Distance (m) of each cloud point to the mesh surface. The surface is sampled densely (4 subdivisions per
    triangle) and the nearest sample is used, so this is an upper bound that is tight to about edge/8."""
    return cKDTree(_samples(mesh)).query(np.asarray(cloud, float))[0]


def colour_vertices(mesh: Mesh, rgb: np.ndarray, K: np.ndarray, T_cam_map: np.ndarray) -> np.ndarray:
    """(V, 3) uint8 colours of the vertices projected into `rgb`; outside the image (or behind the camera) grey."""
    v = np.asarray(mesh[0], float) @ T_cam_map[:3, :3].T + T_cam_map[:3, 3]
    z = np.where(v[:, 2] > 1e-6, v[:, 2], np.nan)
    u = np.round(v[:, 0] / z * K[0, 0] + K[0, 2])
    w = np.round(v[:, 1] / z * K[1, 1] + K[1, 2])
    H, W = rgb.shape[:2]
    ok = (u >= 0) & (u < W) & (w >= 0) & (w < H)
    out = np.full((len(v), 3), 128, np.uint8)
    out[ok] = rgb[w[ok].astype(int), u[ok].astype(int)]
    return out


def _stats(d: np.ndarray) -> dict:
    return {"mean": float(d.mean()), "p95": float(np.percentile(d, 95)), "n": len(d)} if len(d) else {"n": 0}


def mesh_distance(
    a: Mesh, b: Mesh, *, max_range_from: np.ndarray | None = None, bands: Sequence[float] = (15.0, 30.0)
) -> dict:
    """Distance of mesh `a`'s surface to mesh `b` (one direction): {mean, p95, n, bands: {"0-15": {...}, ...}}.
    Bands split `a`'s samples by range from the nearest of the `max_range_from` points (sensor positions)."""
    pa = _samples(a)
    d = mesh_to_cloud_distance(b, pa)
    out = _stats(d) | {"bands": {}}
    if max_range_from is not None:
        r = cKDTree(np.atleast_2d(np.asarray(max_range_from, float))).query(pa)[0]
        edges = [0.0, *bands, np.inf]
        for lo, hi in pairwise(edges):
            label = f"{lo:g}-{hi:g}" if np.isfinite(hi) else f">{lo:g}"
            out["bands"][label] = _stats(d[(r >= lo) & (r < hi)])
    return out
