"""Stop short or clear for a car crossing the route (CARLA nominal 9950/9954, a1b r4/9907, r8/9900): the ego braked at the
limit only ~1 s before the car arrived, after it could no longer stop short, and was hit with its nose in the car's lane."""

import dataclasses

import numpy as np

from hybrid_av.eval.runner import run_episode
from hybrid_av.geometry import obb_overlap
from hybrid_av.mpc.controller import MPCConfig
from hybrid_av.planning.reference import ReferenceConfig
from hybrid_av.rl.expert import ConstantAction
from hybrid_av.scenarios import make_scenario
from hybrid_av.sim.litesim.sim import LiteSim
from hybrid_av.stack import AutonomyStack
from hybrid_av.types import ObjectClass, ObjectState
from hybrid_av.vehicle.actuation import LongitudinalMap
from hybrid_av.vehicle.params import VehicleParams

XC, SPEED, LAT0 = 40.0, 9.1, 16.4  # lane x, car speed (logged 9.1-10.6 m/s), lateral start (logged 14-18 m at 1.3-1.8 s)


def _run(d, visible_lat=np.inf):
    """Ego cruises at ~8.2 m/s; the car (driving in -y) reaches the ego's centreline when the ego CG is d m short of XC."""
    sc = dataclasses.replace(make_scenario("nominal", 50000, {"traffic": False}), ego_start_speed=7.0)
    t0 = (XC - d) / 8.2 - LAT0 / SPEED

    def obj(t):
        return ObjectState(1, ObjectClass.CAR, XC, LAT0 - SPEED * (t - t0), 0.0, -np.pi / 2, 4.2, 2.0, 1.5, 0.0, -SPEED)

    def seen(t):
        return (obj(t),) if abs(obj(t).y) < visible_lat else ()

    sim = LiteSim(VehicleParams(), LongitudinalMap())
    reset, step = sim.reset, sim.step
    sim.reset = lambda s: dataclasses.replace(reset(s), objects=seen(0.0))
    sim.step = lambda c: (lambda r: (dataclasses.replace(r[0], objects=seen(r[0].ego.t)), r[1]))(step(c))
    stack = AutonomyStack(VehicleParams(), LongitudinalMap(), MPCConfig(), ReferenceConfig())
    tr = run_episode(sim, sc, stack, ConstantAction()).trace
    p = VehicleParams()
    hit = False
    for k in range(len(tr["t"])):
        o = obj(tr["t"][k])
        e = (tr["x"][k] + tr["ego_box"][2], tr["y"][k], tr["psi"][k], p.length, p.width)
        hit |= obb_overlap(e, (o.x, o.y, o.yaw, o.length, o.width))
    return tr, hit


def test_stops_short_of_the_lane_when_it_still_can():
    # logged 9950/9954: the car is seen 1.8 s out; the ego could stop short but braked too late (hit with v=0..2 m/s)
    for d in (-1.0, 0.0):
        tr, hit = _run(d)
        assert not hit, d


def test_does_not_brake_inside_the_lane_when_it_cannot_stop_short():
    # the car is first seen 9 m from the centreline (~1 s): stopping short is impossible at 8 m/s, so no braking in the lane
    # (the contact itself is unavoidable here: the car is seen too late; the old code braked at -4.5 m/s2 inside the lane)
    tr, _ = _run(-4.0, visible_lat=9.0)
    k = (tr["x"] > XC - 5.0) & (tr["x"] < XC + 3.0)  # the ego's nose is in or at the lane
    assert tr["ax"][k].min() > -2.0 and tr["vx"][k].min() > 7.0
