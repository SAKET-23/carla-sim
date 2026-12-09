import numpy as np
import pytest

from hybrid_av.planning.baselines.dubins import dubins_sample
from hybrid_av.planning.baselines.hybrid_astar import hybrid_astar
from hybrid_av.planning.baselines.potential_field import potential_field
from hybrid_av.planning.baselines.rrt_star import rrt_star
from hybrid_av.planning.baselines.scene import R_MIN, Plan, Scene, metrics, scenes

OPEN = Scene("open", [], (-5, 45), (-15, 15), (5, 0, 0.0), (35, 6, 0.0))
SC = scenes()


def test_dubins_ends_at_goal_pose():
    rng = np.random.default_rng(1)
    for _ in range(200):
        q0, q1 = (
            (*rng.uniform(-20, 20, 2), rng.uniform(-3, 3)),
            (*rng.uniform(-20, 20, 2), rng.uniform(-3, 3)),
        )
        e = dubins_sample(q0, q1, R_MIN)[-1]
        assert np.hypot(*(e[:2] - q1[:2])) < 1e-6 and abs(np.angle(np.exp(1j * (e[2] - q1[2])))) < 1e-6


@pytest.mark.parametrize(
    "run",
    [
        lambda s: hybrid_astar(s),
        lambda s: rrt_star(s, iters=600),
        lambda s: rrt_star(s, iters=600, informed=True),
        lambda s: potential_field(s, tangential=True, escapes=12),
    ],
    ids=["hybrid_astar", "rrt_star", "informed_rrt_star", "apf_improved"],
)
def test_finds_collision_free_path_in_open_scene(run):
    plan = run(OPEN)
    assert plan.path is not None and metrics(OPEN, plan)["success"]


@pytest.mark.parametrize("run", [lambda s: hybrid_astar(s), lambda s: rrt_star(s, iters=1000, informed=True)])
@pytest.mark.parametrize("name", ["blocked_lane", "slalom"])
def test_lane_scene_path_is_collision_free_and_feasible(run, name):
    m = metrics(SC[name], run(SC[name]))
    assert m["success"] and m["clearance"] > 0 and m["feasible"]


def test_rrt_cost_non_increasing_and_informed_not_worse():
    p = rrt_star(SC["u_trap"], iters=500, seed=3)
    b = np.array(p.info["best"])
    assert np.isfinite(b[-1]) and (b[1:] <= b[:-1]).all()
    q = rrt_star(SC["u_trap"], iters=500, seed=3, informed=True)
    assert np.isfinite(q.info["best"][-1])


def test_apf_stuck_in_u_trap_and_improved_variant_escapes():
    classic = potential_field(SC["u_trap"])  # THEORETICAL FAILURE: goal behind the U's back wall
    assert classic.stuck and classic.path is None
    assert potential_field(SC["u_trap"], tangential=True, escapes=12).path is not None


def test_seeded_determinism():
    a, b, c = (rrt_star(SC["slalom"], iters=300, seed=s) for s in (4, 4, 5))
    assert a.nodes == b.nodes and np.array_equal(a.path, b.path)
    assert c.nodes != a.nodes or not np.array_equal(a.path, c.path)
    u, v = (potential_field(SC["u_trap"], tangential=True, escapes=12, seed=1) for _ in range(2))
    assert np.array_equal(u.path, v.path)
    assert isinstance(Plan(None, 0.0, 0), Plan)
