import subprocess
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from hybrid_av.eval.ate import (
    associate,
    ate_first_m,
    ate_rmse,
    ate_section,
    drift_per_km,
    rpe_percent,
    rpe_pose,
    section_masks,
    umeyama,
)


def path(n=200):
    t = np.linspace(0, 20, n)
    return np.c_[10 * np.cos(t / 5), 10 * np.sin(t / 5), 0.1 * t]


def test_rigid_transform_gives_zero_ate():
    gt = path()
    th = 0.7
    R = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    est = gt @ R.T + [5.0, -3.0, 1.0]
    assert ate_rmse(est, gt) < 1e-9
    assert ate_rmse(est, gt, align=False) > 1.0


def test_known_noise_level():
    gt = path(2000)
    rng = np.random.default_rng(0)
    noise = rng.normal(size=gt.shape)
    noise -= noise.mean(0)
    noise *= 0.1 / np.sqrt((noise**2).sum(1).mean())
    assert ate_rmse(gt + noise, gt) == pytest.approx(0.1, rel=0.05)


def test_umeyama_recovers_rotation():
    gt = path()
    R, t, s = umeyama(gt, gt + [1, 2, 3])
    np.testing.assert_allclose(R, np.eye(3), atol=1e-9)
    np.testing.assert_allclose(t, [1, 2, 3], atol=1e-9)
    assert s == 1.0


def test_umeyama_with_scale_2d():
    gt = path()[:, :2]
    R, _t, s = umeyama(gt, 2.0 * gt, with_scale=True)
    assert s == pytest.approx(2.0) and R.shape == (2, 2)


def test_ate_first_m_scores_first_100_m_only():
    gt = np.c_[np.linspace(0, 200, 401), np.zeros(401), np.zeros(401)]
    est = gt.copy()
    est[gt[:, 0] > 100, 1] += 1.0  # error appears only after 100 m
    assert ate_first_m(est, gt) < 1e-9 and ate_first_m(est, gt, first_m=None) > 0.1
    assert ate_first_m(est, gt, align=True) < 1e-9


def test_rpe_one_percent_scale_drift():
    gt = np.c_[np.linspace(0, 200, 401), np.zeros(401), np.zeros(401)]
    assert rpe_percent(gt * 1.01, gt) == pytest.approx(1.0, rel=1e-6)


def test_associate_nearest_timestamp():
    i, j = associate(np.array([0.0, 0.05, 0.1]), np.array([0.001, 0.049, 0.2]))
    assert i.tolist() == [0, 1] and j.tolist() == [0, 1]


def line(n=1001, scale=1.0, yaw_per_m=0.0):
    """Poses (N, 7) xyz+quat(xyzw) along x with 1 m spacing; yaw grows linearly (deg per m)."""
    x = np.arange(n, dtype=float) * scale
    q = Rotation.from_euler("z", np.arange(n) * yaw_per_m, degrees=True).as_quat()
    return np.c_[x, np.zeros(n), np.zeros(n), q]


def test_rpe_zero_for_identical():
    g = line()
    assert rpe_pose(g, g) == pytest.approx((0.0, 0.0), abs=1e-9)


def test_rpe_known_drift():
    t, _ = rpe_pose(line(scale=1.01), line())
    assert t == pytest.approx(1.0, abs=0.02)


def test_rpe_known_yaw_drift():
    _, r = rpe_pose(line(yaw_per_m=0.001), line())
    assert r == pytest.approx(0.1, abs=0.01)


def test_rpe_accepts_matrices():
    g = line(300)
    T = np.tile(np.eye(4), (300, 1, 1))
    T[:, :3, :3] = Rotation.from_quat(g[:, 3:]).as_matrix()
    T[:, :3, 3] = g[:, :3]
    assert rpe_pose(T, g) == pytest.approx((0.0, 0.0), abs=1e-9)


def test_ate_section_aligned_vs_unaligned():
    gt = path()
    est = gt + [0.3, 0.0, 0.0]
    m = np.ones(len(gt), bool)
    assert ate_section(est, gt, m, align=False) == pytest.approx(0.3)
    assert ate_section(est, gt, m, align=True) < 1e-9


def test_drift_per_km_scale_error():
    assert drift_per_km(line(scale=1.01)[:, :3], line()[:, :3]) == pytest.approx(10.0)


def test_section_masks_partition():
    gt = line()[:, :3]
    m = section_masks(gt, {"a": (0, 300), "b": (300, 1000)})
    assert not (m["a"] & m["b"]).any() and (m["a"] | m["b"]).all()


EVO = Path(".venv-evo/bin")


@pytest.mark.integration
@pytest.mark.skipif(not (EVO / "evo_ape").exists(), reason="run infra/slam/evo_check.sh to create .venv-evo")
def test_matches_evo(tmp_path):
    gt = line(401, yaw_per_m=0.01)
    est = line(401, scale=1.003, yaw_per_m=0.012)
    stamps = np.arange(401) * 0.1
    for name, p in (("gt", gt), ("est", est)):
        np.savetxt(tmp_path / f"{name}.txt", np.c_[stamps, p], fmt="%.9f")

    def evo(cmd, *args):
        out = subprocess.run(
            [str(EVO / cmd), "tum", str(tmp_path / "gt.txt"), str(tmp_path / "est.txt"), *args, "--no_warnings"],
            capture_output=True, text=True, check=True,
        ).stdout  # fmt: skip
        return {
            k: float(v)
            for k, v in (
                ln.split() for ln in out.splitlines() if ln.split()[:1] and ln.split()[0] in ("rmse", "mean")
            )
        }

    assert evo("evo_ape", "-r", "trans_part")["rmse"] == pytest.approx(
        ate_rmse(est[:, :3], gt[:, :3], align=False), abs=1e-3
    )
    t, _ = rpe_pose(est, gt, 100.0)
    assert evo("evo_rpe", "-r", "trans_part", "-d", "100", "-u", "m", "--all_pairs", "-t", "0.005")[
        "mean"
    ] == pytest.approx(t, abs=1e-3)  # metres per 100 m
