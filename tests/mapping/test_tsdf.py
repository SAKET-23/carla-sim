import cv2
import numpy as np
import pytest

from hybrid_av.mapping.tsdf import (
    colour_vertices,
    integrate_rgbd,
    mesh_distance,
    stereo_depth,
)

K = np.array([[200.0, 0, 160], [0, 200.0, 120], [0, 0, 1]])


def _wall(z=5.0, frames=3):
    return [np.full((240, 320), z, np.float32) for _ in range(frames)], [np.eye(4)] * frames


def _plane_mesh(z=0.0, n=20, size=2.0):
    g = np.linspace(-size, size, n + 1)
    v = np.array([(x, y, z) for x in g for y in g], np.float32)
    f = [(i * (n + 1) + j, (i + 1) * (n + 1) + j, i * (n + 1) + j + 1) for i in range(n) for j in range(n)]
    f += [
        ((i + 1) * (n + 1) + j, (i + 1) * (n + 1) + j + 1, i * (n + 1) + j + 1)
        for i in range(n)
        for j in range(n)
    ]
    return v, np.array(f, np.int32)


def test_rgbd_flat_wall():
    depth, poses = _wall()
    v, f = integrate_rgbd(None, depth, K, poses, voxel=0.05, sdf_trunc=0.15)
    assert len(v) > 100 and len(f) > 100
    assert np.abs(v[:, 2] - 5.0).max() < 0.05


def test_mesh_distance_zero_for_same_mesh():
    m = _plane_mesh()
    d = mesh_distance(m, m)
    assert d["mean"] == pytest.approx(0.0, abs=1e-6) and d["p95"] == pytest.approx(0.0, abs=1e-6)


def test_mesh_distance_known_offset():
    a, b = _plane_mesh(0.0), _plane_mesh(0.2)
    d = mesh_distance(a, b, max_range_from=np.array([0.0, 0.0, 0.0]), bands=(1.0, 2.0))
    assert d["mean"] == pytest.approx(0.2, abs=0.02)
    assert set(d["bands"]) == {"0-1", "1-2", ">2"}
    assert d["bands"]["0-1"]["mean"] == pytest.approx(0.2, abs=0.02)


def test_depth_max_cuts_far_points():
    depth, poses = _wall(z=40.0)
    v, f = integrate_rgbd(None, depth, K, poses, depth_max=30.0)
    assert len(v) == 0 and len(f) == 0
    mixed = np.full((240, 320), 5.0, np.float32)
    mixed[:, 160:] = 40.0
    v, _ = integrate_rgbd(None, [mixed] * 2, K, [np.eye(4)] * 2, depth_max=30.0)
    assert len(v) > 0 and v[:, 2].max() < 6.0 and v[:, 0].max() < 0.5


def test_colour_vertices_projects_known_pixel():
    rgb = np.zeros((240, 320, 3), np.uint8)
    rgb[120 + 20, 160 + 40] = (
        10,
        20,
        30,
    )  # pixel (u=200, v=140) is the projection of (0.2 * z, 0.1 * z, z), z = 1
    verts = np.array([[0.2, 0.1, 1.0], [0, 0, -1.0], [50.0, 0, 1.0]], np.float32)
    c = colour_vertices((verts, np.zeros((0, 3), np.int32)), rgb, K, np.eye(4))
    assert c.tolist() == [[10, 20, 30], [128, 128, 128], [128, 128, 128]]


def test_stereo_depth_path_runs_on_synthetic_pair():
    fx, B, z = 400.0, 0.5, 10.0
    d = round(fx * B / z)  # 20 px
    tex = np.random.default_rng(0).integers(0, 255, (240, 320 + d), np.uint8)
    tex = cv2.GaussianBlur(tex, (3, 3), 0)
    left, right = tex[:, :-d], tex[:, d:]  # a feature sits d px further left in the right image
    depth = stereo_depth(left, right, fx, B)
    got = np.median(depth[60:180, 120:300])
    assert got == pytest.approx(z, rel=0.05)


# linux/amd64 container only (vdbfusion has no macOS wheels): pytest -m vdbfusion tests/mapping/test_tsdf.py
@pytest.mark.vdbfusion
def test_plane_scans_give_flat_mesh():
    pytest.importorskip("vdbfusion")
    from hybrid_av.mapping.tsdf import integrate_lidar

    v, _ = integrate_lidar(*_ground_scans(), voxel=0.1)
    assert len(v) and np.abs(v[:, 2]).max() < 0.1


@pytest.mark.vdbfusion
def test_sphere_radius():
    pytest.importorskip("vdbfusion")
    from hybrid_av.mapping.tsdf import integrate_lidar

    g = np.random.default_rng(0).normal(size=(20000, 3))
    sphere = 3.0 * g / np.linalg.norm(g, axis=1, keepdims=True)
    v, _ = integrate_lidar([sphere + 0.0], [np.eye(4)], voxel=0.1)
    assert abs(np.linalg.norm(v, axis=1).mean() - 3.0) < 0.1


@pytest.mark.vdbfusion
def test_pose_shift_moves_mesh():
    pytest.importorskip("vdbfusion")
    from hybrid_av.mapping.tsdf import integrate_lidar

    scans, poses = _ground_scans()
    shifted = [p.copy() for p in poses]
    for p in shifted:
        p[2, 3] += 1.0
    z0 = integrate_lidar(scans, poses)[0][:, 2].mean()
    assert integrate_lidar(scans, shifted)[0][:, 2].mean() - z0 == pytest.approx(1.0, abs=0.1)


def _ground_scans():
    rng = np.random.default_rng(1)
    xy = rng.uniform(-8, 8, (20000, 2))
    pts = np.c_[xy, np.zeros(len(xy)) - 1.5] + 0.0  # ground seen from a sensor 1.5 m up
    return [pts] * 3, [np.eye(4)] * 3


def test_reconstruct_synthetic_camera(tmp_path):
    import importlib.util
    import json
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "reconstruct", Path(__file__).resolve().parents[2] / "scripts/reconstruct.py"
    )
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.main(["--depth", "camera", "--synthetic", "--frames", "3", "--voxel", "0.2", "--out", str(tmp_path)])
    r = json.loads((tmp_path / "metrics.json").read_text())
    assert (tmp_path / "mesh.png").exists() and r["within_0.1m"] > 0.95


def test_open3d_backend_agrees_with_numpy():
    pytest.importorskip("open3d")
    depth, poses = _wall(frames=2)
    a = integrate_rgbd(None, depth, K, poses, voxel=0.05, sdf_trunc=0.15)
    b = integrate_rgbd(None, depth, K, poses, voxel=0.05, sdf_trunc=0.15, backend="open3d")
    assert len(b[0]) > 100 and np.abs(b[0][:, 2] - 5.0).max() < 0.05  # both put the surface on the wall
    d = mesh_distance(a, b)
    assert d["mean"] < 0.05 and d["p95"] < 0.05  # within one voxel
