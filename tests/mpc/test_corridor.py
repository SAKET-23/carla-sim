import numpy as np

from hybrid_av.mpc.cbf import cbf_rows
from hybrid_av.mpc.corridor import corridor_from_trajectory, reference_from_trajectory, resample_predictions
from hybrid_av.types import Hypothesis, LocalTrajectory, ObjectClass, PredictedObject

T = np.arange(41) * 0.1


def _traj(t0=10.0, v=10.0, psi=None, status="ok", specs=(), d=(1.75, -1.75), x0=5.0):
    psi = np.zeros(41) if psi is None else psi
    x = x0 + np.concatenate([[0.0], np.cumsum(v * 0.1 * np.cos(psi[1:]))])
    y = np.concatenate([[0.0], np.cumsum(v * 0.1 * np.sin(psi[1:]))])
    return LocalTrajectory(
        T, x, y, psi, np.full(41, v), np.full(41, 0.01), np.zeros(41), status, 0.0, t0,
        np.full(41, d[0]), np.full(41, d[1]), specs,
    )  # fmt: skip


def _nodes(t, n=21, dt=0.05):
    return t + dt * np.arange(n)


def test_reference_exact_at_shared_nodes():
    tr = _traj(psi=np.linspace(0.0, 0.4, 41))
    ref, flag = reference_from_trajectory(tr, 10.0 + T[:21])
    assert not flag
    for a, b in ((ref.x, tr.x), (ref.y, tr.y), (ref.psi, tr.psi), (ref.v, tr.v), (ref.kappa, tr.kappa)):
        assert np.max(np.abs(a - b[:21])) < 1e-9


def test_reference_s_starts_at_zero_at_first_point():
    tr = _traj()
    ref, _ = reference_from_trajectory(tr, 10.0 + T[:21])
    assert ref.s[0] == 0.0 and np.allclose(ref.s, ref.x - tr.x[0])
    ref, _ = reference_from_trajectory(tr, _nodes(10.10))  # read later: s is still from the first point
    assert abs(ref.s[0] - 1.0) < 1e-9


def test_reference_reads_trajectory_at_age_plus_delay():
    tr = _traj()
    ref, flag = reference_from_trajectory(tr, _nodes(10.10))
    assert not flag and abs(ref.x[0] - (tr.x[0] + 1.0)) < 1e-9


def test_psi_unwrap_across_pi():
    psi = np.linspace(np.pi - 0.2, np.pi + 0.2, 41)
    ref, _ = reference_from_trajectory(_traj(psi=np.angle(np.exp(1j * psi))), 10.0 + T[:21])
    assert np.max(np.abs(np.diff(ref.psi))) < 0.02 and abs(ref.psi[0] - ref.psi[-1]) < 0.21


def test_short_trajectory_extended_and_flagged():
    tr = _traj()
    ref, flag = reference_from_trajectory(tr, 10.0 + 3.8 + 0.05 * np.arange(11))
    assert flag
    assert abs(ref.x[-1] - (tr.x[-1] + 10.0 * 0.3)) < 1e-9 and ref.kappa[-1] == 0.0 and ref.v[-1] == 10.0
    assert abs(ref.s[-1] - (tr.x[-1] - tr.x[0] + 10.0 * 0.3)) < 1e-9  # s keeps growing at constant speed


def test_stale_trajectory_flagged():
    tr = _traj()
    assert reference_from_trajectory(tr, _nodes(10.5))[1] is False
    assert reference_from_trajectory(tr, _nodes(10.55))[1] is True


def test_stop_trajectory_with_empty_specs_is_still_read():
    tr = _traj(v=0.0, status="stop", specs=())
    ref, flag = reference_from_trajectory(tr, 10.0 + T[:21])
    assert not flag and np.all(ref.v == 0.0) and np.all(ref.s == 0.0)


def test_corridor_halfplanes_match_dleft_dright():
    tr = _traj(psi=np.linspace(0.0, 0.4, 41), d=(2.0, -1.5))
    t_nodes = 10.0 + T[:21]
    ref, _ = reference_from_trajectory(tr, t_nodes)
    c = corridor_from_trajectory(tr, t_nodes)
    n = np.column_stack([-np.sin(ref.psi), np.cos(ref.psi)])
    p = np.column_stack([ref.x, ref.y])
    pl, pr = p + 2.0 * n, p + -1.5 * n
    assert np.allclose(np.sum(c.n_left * pl, 1)[1:], c.c_left[1:]) and np.allclose(
        np.sum(c.n_right * pr, 1)[1:], c.c_right[1:]
    )
    assert np.all(np.sum(c.n_left * p, 1)[1:] < c.c_left[1:]) and np.all(
        np.sum(c.n_right * p, 1)[1:] < c.c_right[1:]
    )
    assert (
        c.n_left.shape == (21, 2) and c.c_left.shape == (21,) and not c.n_left[0].any() and c.c_left[0] == 1.0
    )


def test_resample_predictions_holds_last_pose_beyond_3s():
    k = np.arange(31) * 0.1
    h = Hypothesis(0.8, 2.0 * k, np.zeros(31), np.zeros(31), np.full(31, 0.3))
    po = PredictedObject(7, ObjectClass.CAR, (4.5, 1.9, 1.5), (h,))
    (r,) = resample_predictions([po], 5.0, 5.0 + np.array([0.0, 0.05, 1.0, 3.0, 3.5]))
    assert np.allclose(r.x[0], [0.0, 0.1, 2.0, 6.0, 6.0]) and r.prob[0] == 0.8 and r.radius.shape == (1, 5)


def test_cbf_rows_linear_and_gamma_scaling():
    rows = np.tile([0.0, 0.0, 1.0], (4, 2, 1))
    rows[:, 0] = [[1.0, 0.0, 10.0], [1.0, 0.0, 9.0], [1.0, 0.0, 8.0], [0.0, 0.0, 1.0]]
    out = cbf_rows(rows, 0.3)
    assert out.shape == (3, 2, 5)
    assert np.allclose(out[0, 0], [1.0, 0.0, -0.7, 0.0, 9.0 - 7.0])
    assert np.allclose(cbf_rows(rows, 0.0)[0, 0], [1.0, 0.0, -1.0, 0.0, -1.0])
    assert np.allclose(out[2, 0], [0, 0, 0, 0, 1]) and np.allclose(
        out[:, 1], [0, 0, 0, 0, 1]
    )  # unused: neutral
    assert np.allclose(cbf_rows(2.0 * rows * [1, 1, 1], 0.3)[0, 0, :4], 2.0 * out[0, 0, :4])
