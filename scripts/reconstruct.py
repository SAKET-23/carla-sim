"""TSDF reconstruction at one of three depth levels, with mesh renders (X4 A17).

  uv run python scripts/reconstruct.py --depth {camera,stereo} --synthetic --out runs/videos/x4_a17/camera
  --depth lidar needs vdbfusion (linux/amd64, pod): integrate_lidar on a bag is wired in B-tasks.
--synthetic renders a street (ground, two walls, a facade) from a camera driving along +x; `camera` integrates the
rendered depth, `stereo` runs offline cv2.StereoSGBM on a textured rendered pair first. Prints the error against the
analytic planes and the build time.
"""

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection

from hybrid_av.mapping.tsdf import integrate_rgbd, stereo_depth

# the street is bounded to 4 m height, |y| <= 6, x <= 40 so renders stay readable
# map frame x forward, y left, z up; camera optical (x right, y down, z forward)
R_MAP_CAM = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)
PLANES = ((2, 0.0), (1, 6.0), (1, -6.0), (0, 40.0))  # (axis, offset): ground z=0, walls y=+-6, facade x=40
K = np.array([[200.0, 0, 160], [0, 200.0, 120], [0, 0, 1]])
BASELINE, CAM_Z = 0.5, 1.5


def pose(x: float, y: float = 0.0) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R_MAP_CAM, (x, y, CAM_Z)
    return T


def render(T: np.ndarray, tex: np.ndarray, size=(240, 320)) -> tuple[np.ndarray, np.ndarray]:
    """Ray-cast depth (z along the optical axis) and a world-anchored noise texture for one camera pose."""
    H, W = size
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    rays = (
        np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u, float)], -1) @ T[:3, :3].T
    )
    depth, img = np.full((H, W), np.inf), np.zeros((H, W), np.uint8)
    for ax, off in PLANES:
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (off - T[ax, 3]) / rays[..., ax]  # t is the camera z because the ray has z_cam = 1
        hit = (t > 0) & (t < depth)
        p = np.where(hit[..., None], T[:3, 3] + rays * np.where(hit, t, 0.0)[..., None], 0.0)
        hit &= (
            (p[..., 2] <= 4.0) & (np.abs(p[..., 1]) <= 6.001) & (p[..., 0] <= 40.001)
        )  # street is 6 m x 4 m x 40 m
        a, b = [k for k in range(3) if k != ax]
        tx = tex[(np.floor(p[..., a] * 40) % 256).astype(int), (np.floor(p[..., b] * 40) % 256).astype(int)]
        depth, img = np.where(hit, t, depth), np.where(hit, tx, img)
    return np.where(np.isfinite(depth), depth, 0.0).astype(np.float32), img


def plane_error(v: np.ndarray) -> np.ndarray:
    return np.min([np.abs(v[:, ax] - off) for ax, off in PLANES], axis=0)


def draw(mesh, out: Path, title: str) -> None:
    v, f = mesh
    fig, axs = plt.subplots(1, 2, figsize=(12, 5))
    for ax, (i, j), lab in zip(axs, ((0, 1), (0, 2)), ("top (x, y)", "side (x, z)"), strict=True):
        tri = v[f][:, :, [i, j]]
        pc = PolyCollection(
            tri, array=v[f][:, :, 2 if j == 1 else 1].mean(1), cmap="viridis", linewidths=0.1, edgecolors="k"
        )
        ax.add_collection(pc)
        ax.autoscale()
        ax.set_aspect("equal")
        ax.set_title(f"{title}: {lab}")
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--depth", choices=("lidar", "camera", "stereo"), required=True)
    ap.add_argument("--synthetic", action="store_true", help="the only data source on the Mac")
    ap.add_argument("--frames", type=int, default=10)
    ap.add_argument("--voxel", type=float, default=0.05)
    ap.add_argument("--depth-max", type=float, default=30.0)
    ap.add_argument("--backend", choices=("numpy", "open3d"), default="numpy")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.depth == "lidar":
        raise SystemExit("--depth lidar needs vdbfusion (linux/amd64 pod image); not available here")
    if not a.synthetic:
        raise SystemExit(
            "only --synthetic is wired on the Mac; bag input arrives with the x4_depth_street capture"
        )
    a.out.mkdir(parents=True, exist_ok=True)
    tex = cv2_blur(np.random.default_rng(0).integers(0, 255, (256, 256), np.uint8))
    poses = [pose(2.0 * i) for i in range(a.frames)]
    t0 = time.perf_counter()
    depths = []
    for T in poses:
        d, left = render(T, tex)
        if a.depth == "stereo":  # right camera: 0.5 m to the right = -y in the map frame
            _, right = render(pose(T[0, 3], -BASELINE), tex)
            d = stereo_depth(left, right, K[0, 0], BASELINE)
        depths.append(d)
    t_render = time.perf_counter() - t0
    t0 = time.perf_counter()
    mesh = integrate_rgbd(
        None, depths, K, poses, voxel=a.voxel, sdf_trunc=3 * a.voxel, depth_max=a.depth_max, backend=a.backend
    )
    build = time.perf_counter() - t0
    err = plane_error(mesh[0])
    res = {
        "depth": a.depth, "backend": a.backend, "voxel": a.voxel, "frames": a.frames, "vertices": len(mesh[0]), "faces": len(mesh[1]),
        "mean_err_m": float(err.mean()), "p95_err_m": float(np.percentile(err, 95)), "within_0.1m": float((err < 0.1).mean()),
        "build_s": build, "fps": a.frames / build, "render_s": t_render,
    }  # fmt: skip
    draw(mesh, a.out / "mesh.png", f"{a.depth} voxel {a.voxel}")
    (a.out / "metrics.json").write_text(json.dumps(res))
    print(json.dumps(res))


def cv2_blur(img: np.ndarray) -> np.ndarray:
    import cv2

    return cv2.GaussianBlur(img, (3, 3), 0)


if __name__ == "__main__":
    main()
