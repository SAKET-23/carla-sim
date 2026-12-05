"""A17: the frenet stack reads the X3 costmap (mapping: local) and IMM predictions (a tracker), not ground truth."""

from dataclasses import replace
from pathlib import Path

import numpy as np

from hybrid_av.config import load_dataclass
from hybrid_av.eval.runner import run_episode
from hybrid_av.mapping.costmap import LETHAL, UNKNOWN_COST, build_costmap
from hybrid_av.mpc.controller import MPCConfig
from hybrid_av.planning.lattice import LatticeConfig
from hybrid_av.planning.reference import ReferenceConfig
from hybrid_av.planning.route import RouteBuilder
from hybrid_av.prediction.blend import predict_objects
from hybrid_av.rl.expert import ConstantAction
from hybrid_av.sim.base import Scenario, ScriptedActor
from hybrid_av.sim.litesim.sim import LiteSim
from hybrid_av.stack import AutonomyStack
from hybrid_av.types import ObjectClass, ObjectState, PolicyAction, TrackDetail
from hybrid_av.vehicle.actuation import LongitudinalMap
from hybrid_av.vehicle.params import VehicleParams
from tests.mapping.test_costmap import commit, scene
from tests.prediction.test_lane_aligned import car
from tests.test_stack import _obs_on
from tests.test_stack import test_route_mode_output_is_bit_identical_to_legacy as test_route_mode_unchanged  # noqa: F401

ROOT = Path(__file__).resolve().parents[2]
NOMINAL = PolicyAction(1.0, 0.0, 0.0)


class Tracks:
    """Stand-in for Tracker: the stack only calls track_details()."""

    def __init__(self, details=()):
        self.details = list(details)

    def track_details(self):
        return self.details


def _stack(route, lanes=(0, 0), **kw):
    st = AutonomyStack(
        VehicleParams(),
        LongitudinalMap(),
        load_dataclass(MPCConfig, ROOT / "configs/mpc/frenet.yaml"),
        ReferenceConfig(),
        "frenet",
        load_dataclass(LatticeConfig, ROOT / "configs/planning/frenet.yaml"),
        **kw,
    )
    st.reset(route, lanes)
    return st


def cone_scenario(lateral=0.9):
    route = RouteBuilder.straight(150, 13.89)
    cones = tuple(
        ScriptedActor(
            i + 1,
            ObjectClass.CAR,
            "static_obstacle",
            {"s": 40.0 + 3.0 * i, "lateral": lateral, "length": 0.5, "width": 0.5},
        )
        for i in range(5)
    )
    return Scenario("construction", 0, route, None, (), 1.0, cones, (), (), 30.0, 8.0, 0.0, (0, 0))


def _drive(stack, scn):
    return run_episode(LiteSim(VehicleParams(), LongitudinalMap()), scn, stack, ConstantAction())


def _hits(res):
    return sum(v for k, v in res.infractions.items() if k.startswith("collision"))


def test_litesim_construction_scenario_uses_costmap_only():
    scn = cone_scenario()
    res = _drive(
        _stack(scn.route, mapping="local", tracker=Tracks()), scn
    )  # no tracks: the planner sees no objects
    assert _hits(res) == 0 and res.route_completion == 1.0
    assert np.abs(res.trace["y"]).max() > 0.2  # it moved away from the cones
    blind = _drive(_stack(scn.route, tracker=Tracks()), scn)  # negative control: no map, no objects
    assert _hits(blind) > 0


def test_cutin_hypothesis_slows_the_candidate():
    route = RouteBuilder.straight(300, 13.89)
    d = car(x=20.0, y=2.0, v=7.0, vlat=-1.2)  # left lane (centre y = 3.5), already drifting into the ego lane
    st = _stack(route, (1, 0), tracker=Tracks([d]))
    (po,) = predict_objects([d], st._graph, st.pred_cfg)
    assert any(
        h.prob >= 0.5 and abs(h.y[-1]) < 1.0 for h in po.hypotheses
    )  # a cut-in hypothesis, prob >= 0.5
    obs = replace(_obs_on(route, 0.0, 10.0), objects=())

    def v2(st):
        t = st.act(obs, NOMINAL).trajectory
        return float(np.interp(t.t0 + 2.0, t.t + t.t0, t.v))

    keeps = replace(
        d, obj=replace(d.obj, y=3.5, vy=0.0), x=np.where(np.arange(7) == 1, 3.5, d.x)
    )  # same car, stays in its lane
    free = _stack(route, (1, 0), tracker=Tracks([keeps]))
    assert v2(st) < v2(free) - 1.0


def test_unknown_cost_default_is_low_not_lethal():
    route = RouteBuilder.straight(150, 13.89)
    st = _stack(route, mapping="local", tracker=Tracks())
    g, L = scene()
    L[int((20 + 40) / 0.2) : int((24 + 40) / 0.2)] = 0.0  # a band of unknown columns across the whole lane
    commit(g, L)
    nx, ny, _ = g._n
    cm = build_costmap(g, np.full((nx, ny), np.nan), None, np.zeros((nx, ny), bool), r_inscribed=1.0, k=3.0)
    assert set(np.unique(cm.cost[:, int((22 - cm.origin[0]) / 0.2)])) == {UNKNOWN_COST}
    st._costmap = lambda obs: cm
    obs = replace(_obs_on(route, 0.0, 10.0), objects=())
    out = st.act(obs, NOMINAL)
    assert out.trajectory.status == "ok" and out.trajectory.v[-1] > 8.0


def test_passing_car_leaves_no_lethal_trail_in_the_stack_costmap():
    """F26: a car crosses the scan; with its confirmed track the stack masks its hits, so no ghost cells remain."""
    route = RouteBuilder.straight(150, 13.89)
    st = _stack(route, mapping="local", tracker=Tracks())
    ego = _obs_on(route, 0.0, 0.0).ego
    lethal = None
    for k in range(60):  # 6 s at 10 Hz: car at y = 6 drives from x = -5 to x = 55
        x = -5.0 + 10.0 * 0.1 * k
        car = ObjectState(9, ObjectClass.CAR, x, 6.0, 0.75, 0.0, 4.5, 1.8, 1.5, 10.0, 0.0)
        st.tracker.details = [TrackDetail(car, np.zeros(7), np.zeros((7, 7)), np.zeros(3), 1.0, False)]
        cm = st._costmap(replace(_obs_on(route, 0.0, 0.0), ego=replace(ego, t=0.1 * k), objects=(car,)))
        if k == 45:  # car now at x = 40, its trail x in 5..30 is behind it
            ix = slice(int((5 - cm.origin[0]) / 0.2), int((30 - cm.origin[0]) / 0.2))
            iy = slice(int((4.5 - cm.origin[1]) / 0.2), int((7.5 - cm.origin[1]) / 0.2))
            lethal = int((cm.cost[ix, iy] == LETHAL).sum())
    assert lethal == 0
