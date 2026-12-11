import dataclasses

import numpy as np

from hybrid_av.eval.runner import course_error, run_episode
from hybrid_av.geometry import obb_overlap
from hybrid_av.mpc.controller import MPCConfig
from hybrid_av.planning.reference import ReferenceConfig
from hybrid_av.planning.route import RouteBuilder
from hybrid_av.rl.expert import ConstantAction
from hybrid_av.scenarios import make_scenario
from hybrid_av.sim.base import Scenario, ScriptedActor
from hybrid_av.sim.litesim.sim import LiteSim
from hybrid_av.sim.triggers import ScriptStep, Trigger
from hybrid_av.stack import AutonomyStack
from hybrid_av.types import EgoState, ObjectClass, ObjectState
from hybrid_av.vehicle.actuation import LongitudinalMap
from hybrid_av.vehicle.params import VehicleParams


def _stack():
    return AutonomyStack(VehicleParams(), LongitudinalMap(), MPCConfig(), ReferenceConfig())


def test_run_episode_straight():
    sc = make_scenario("nominal", 50000, {"traffic": False})
    res = run_episode(LiteSim(VehicleParams(), LongitudinalMap()), sc, _stack(), ConstantAction())
    assert res.route_completion == 1.0 and res.driving_score == 100.0
    assert res.trace["z"].shape[1] == 24 and len(res.trace["t"]) == len(res.trace["delta"])
    ps = res.trace["policy_step"]
    assert ps[0] and not ps[1] and ps[2]
    assert np.isfinite(res.trace["delta_meas"]).all() and "h1" not in res.trace  # LiteSim reports its (lagged) wheel angle
    assert np.isnan(res.trace["obj_dx"]).all()  # no traffic: no nearest object
    assert (
        res.trace["actors_xy"].shape[:2] == (len(res.trace["t"]), 0) and res.trace["route_xy"].shape[1] == 2
    )


def test_delta_meas_is_what_the_sim_reports():
    class Meas(LiteSim):
        def measured_delta(self):
            return 0.123

    sc = make_scenario("nominal", 50000, {"traffic": False})
    res = run_episode(Meas(VehicleParams(), LongitudinalMap()), sc, _stack(), ConstantAction())
    assert (res.trace["delta_meas"] == 0.123).all()


def test_trace_logs_nearest_object_in_ego_frame():
    sc = make_scenario("nominal", 50000, {"traffic": False})
    obj = ObjectState(1, ObjectClass.CAR, 13.0, 4.0, 0.0, 0.0, 4.5, 2.0, 1.5, -3.0, 0.0)
    sim = LiteSim(VehicleParams(), LongitudinalMap())
    reset, step = sim.reset, sim.step
    sim.reset = lambda s: dataclasses.replace(reset(s), objects=(obj,))

    def step_with_obj(c):
        o, i = step(c)
        return dataclasses.replace(o, objects=(obj,)), i

    sim.step = step_with_obj
    tr = run_episode(sim, sc, _stack(), ConstantAction()).trace
    e = np.array([tr["x"][0], tr["y"][0]])
    c, s_ = np.cos(tr["psi"][0]), np.sin(tr["psi"][0])
    d = np.array([13.0, 4.0]) - e
    assert np.allclose([tr["obj_dx"][0], tr["obj_dy"][0]], [c * d[0] + s_ * d[1], -s_ * d[0] + c * d[1]])
    assert np.isclose(tr["obj_vx"][0], -3.0 * c) and np.isclose(tr["obj_vy"][0], 3.0 * s_)


def test_episode_ends_on_collision(monkeypatch):
    sc = make_scenario("nominal", 50000, {"traffic": False})
    parked = ScriptedActor(
        99, ObjectClass.CAR, "parked", {"s": 60.0, "lateral": 0.0, "length": 4.5, "width": 1.9}
    )
    sc = dataclasses.replace(sc, actors=(parked,))
    st = _stack()
    monkeypatch.setattr(st, "_obstacles", lambda *a, **k: [])  # MPC does not see the car
    res = run_episode(LiteSim(VehicleParams(), LongitudinalMap()), sc, st, ConstantAction())
    assert res.infractions["collision_static"] == 1
    assert res.duration < sc.time_limit and res.route_completion < 1.0
    tr, p = res.trace, VehicleParams()
    assert tuple(tr["ego_box"]) == (p.length, p.width, p.a + 0.5 - p.length / 2)  # the sim's collision box
    _, x, y, psi = tr["final_pose"]  # post-step contact pose: the box touches the parked car
    off = tr["ego_box"][2]
    box = (x + off * np.cos(psi), y + off * np.sin(psi), psi, p.length, p.width)
    (ax, ay), yaw, (ln, wd) = tr["final_actors_xy"][0], tr["final_actors_yaw"][0], tr["final_actors_lw"][0]
    assert obb_overlap(box, (ax, ay, yaw, ln, wd))
    assert len(tr["t"]) == len(tr["delta"]) == len(tr["actors_xy"])


class _ForcedInfo:
    """Wraps a Sim; step k >= 3 reports off_road, step 10 reports timeout."""

    def __init__(self, sim):
        self.sim, self.dt, self.n = sim, sim.dt, 0

    def __getattr__(self, name):
        return getattr(self.sim, name)

    def step(self, cmd):
        obs, info = self.sim.step(cmd)
        self.n += 1
        return obs, dataclasses.replace(info, off_road=self.n >= 3, timeout=self.n >= 10)


def test_off_road_step_has_infraction_code():
    from hybrid_av.eval.runner import INFRACTION_KEYS

    sc = make_scenario("nominal", 50000, {"traffic": False})
    sim = _ForcedInfo(LiteSim(VehicleParams(), LongitudinalMap()))
    res = run_episode(sim, sc, _stack(), ConstantAction())
    code = INFRACTION_KEYS.index("off_road_m") + 1
    assert list(res.trace["infraction"][:2]) == [0, 0] and (res.trace["infraction"][2:] == code).all()
    assert res.infractions["off_road_m"] > 0


def test_min_ttc_covers_cross_vehicle():
    from hybrid_av.features.spec import I_CROSS_VEH_TTC, I_VX

    sc = make_scenario("nominal", 50000, {"traffic": False})
    st = _stack()
    real = st.features

    def features(obs):
        f = real(obs)
        f.raw = f.raw.copy()
        f.raw[I_CROSS_VEH_TTC] = 2.5  # lead_ttc stays absent (10)
        f.cross_dist_conflict = 2.5 * max(f.raw[I_VX], 0.1)  # ego arrives with the vehicle: a real conflict
        return f

    st.features = features
    res = run_episode(LiteSim(VehicleParams(), LongitudinalMap()), sc, st, ConstantAction())
    assert res.min_ttc == 2.5


def test_ttc_min_ignores_passing_cross_vehicle():
    from hybrid_av.features.spec import I_CROSS_VEH_TTC

    sc = make_scenario("nominal", 50000, {"traffic": False})
    st = _stack()
    real = st.features

    def features(obs):
        f = real(obs)
        f.raw = f.raw.copy()
        f.raw[I_CROSS_VEH_TTC] = 0.01
        f.cross_dist_conflict = 1000.0  # the ego is far from the conflict point
        return f

    st.features = features
    res = run_episode(LiteSim(VehicleParams(), LongitudinalMap()), sc, st, ConstantAction())
    assert res.min_ttc == 10.0  # lead_ttc, absent


def test_actor_columns_one_per_distinct_car():
    from hybrid_av.eval.runner import _actor_columns
    from hybrid_av.sim.litesim.actors import ActorManager

    sc = make_scenario("merge_deadlock", 0)
    m = ActorManager(sc, sc.route, np.random.default_rng(0))
    ego = EgoState(0, 0, 0, 0, 0, 0, 0)
    frames, cars = [], set()
    for k in range(1200):
        frames.append(list(m.step(k * 0.05, 0.05, ego, 0.0)))
        cars |= {
            (i, n) for i, lane in enumerate(m._cross) for _, n in lane["spawns"]
        }  # (lane, spawn #) = one car
    assert _actor_columns(frames)["actors_xy"].shape[1] == len({o.id for f in frames for o in f}) == len(cars)


def test_course_error_is_zero_on_a_curve_with_sideslip_while_body_heading_is_not():
    from types import SimpleNamespace

    s = np.linspace(0.0, 100.0, 201)
    route = SimpleNamespace(s=s, psi=s / 50.0)  # constant-radius left curve, R = 50 m
    beta = 0.05  # sideslip: direction of travel is the tangent, body points beta to the right
    ego = SimpleNamespace(psi=40.0 / 50.0 - beta, vx=10.0 * np.cos(beta), vy=10.0 * np.sin(beta))
    assert abs(course_error(ego, route, 40.0)) < 1e-9
    assert abs(ego.psi - 40.0 / 50.0) > 0.04


def test_trace_has_every_actor():
    car, ped = ObjectClass.CAR, ObjectClass.PEDESTRIAN
    actors = (
        ScriptedActor(1, car, "lead", {"s0": 40.0, "v_cruise": 8.0, "brake_t": -1.0, "brake_to": 0.0, "brake_decel": 1.0}),
        ScriptedActor(2, car, "parked", {"s": 50.0, "lateral": 3.0, "length": 4.5, "width": 2.0}),
        ScriptedActor(3, ped, "pedestrian_crossing", {"s": 60.0, "speed": 1.0, "side": 1.0},
                      (ScriptStep(Trigger("time", 99.0), "walk", {}),)),
    )  # fmt: skip
    sc = Scenario("t", 0, RouteBuilder.straight(400, 13.89), None, (), 1.0, actors, (), (), 6.0, 8.0)
    tr = run_episode(LiteSim(VehicleParams(), LongitudinalMap()), sc, _stack(), ConstantAction()).trace
    n = len(tr["t"])
    for i in (1, 2, 3):
        for f in ("x", "y", "yaw", "vx", "vy", "length", "width"):
            assert tr[f"act{i}_{f}"].shape == (n,) and np.isfinite(tr[f"act{i}_{f}"]).all()
    assert list(tr["occluder_ids"]) == [2] and list(tr["fv_ids"]) == [1, 3]
    fv = dict(zip(tr["fv_ids"], tr["fv_t"], strict=True))
    assert fv[1] == 0.0 and fv[3] > 1.0  # the pedestrian stays hidden behind the parked car for a while
