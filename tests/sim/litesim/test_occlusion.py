import numpy as np

from hybrid_av.planning.route import RouteBuilder
from hybrid_av.sim.base import Scenario, ScriptedActor
from hybrid_av.sim.litesim.occlusion import first_visible_t, visible
from hybrid_av.sim.litesim.sim import LiteSim
from hybrid_av.types import ActuatorCommand, ObjectClass
from hybrid_av.vehicle.actuation import LongitudinalMap
from hybrid_av.vehicle.params import VehicleParams

BOX = (32.25, 2.0, 4.5, 2.0, 0.0)  # cx, cy, length, width, yaw: x 30..34.5, y 1..3


def test_visible_segment_vs_box():
    assert not visible((0.0, 2.0), (50.0, 2.0), [BOX])  # straight through
    assert visible((0.0, 0.0), (50.0, 0.0), [BOX])  # passes below
    assert visible((0.0, 2.0), (20.0, 2.0), [BOX])  # target in front of the box
    rot = (10.0, 0.0, 6.0, 1.0, np.pi / 2)  # yawed box spans y -3..3, x 9.5..10.5
    assert not visible((0.0, 0.0), (20.0, 0.0), [rot]) and visible((0.0, 5.0), (20.0, 5.0), [rot])


def test_occlusion_first_visible_t():
    # ego drives +x at 8 m/s from x=0, box x 30..34.5, y 1..3, target (40, 3.5): the sight line clears the
    # box corner (34.5, 1.0) at x_e = 80.75/2.5 = 32.3 m
    t = np.arange(0, 6, 0.05)
    n = len(t)
    col = lambda v: np.full(n, float(v))
    trace = {
        "t": t, "x": 8.0 * t, "y": np.zeros(n), "psi": np.zeros(n), "occluder_ids": np.array([2]),
        "act1_x": col(40), "act1_y": col(3.5), "act1_yaw": col(0), "act1_length": col(0.5), "act1_width": col(0.5),
        "act2_x": col(32.25), "act2_y": col(2.0), "act2_yaw": col(0), "act2_length": col(4.5), "act2_width": col(2.0),
    }  # fmt: skip
    fv = first_visible_t(trace)
    assert abs(fv[1] - 32.3 / 8.0) <= 0.05 and 2 not in fv


def test_occluded_object_removed_from_observation():
    route = RouteBuilder.straight(300, 13.89)
    parked = ScriptedActor(
        2, ObjectClass.CAR, "parked", {"s": 50.0, "lateral": 3.0, "length": 4.5, "width": 2.0}
    )
    ped = ScriptedActor(3, ObjectClass.PEDESTRIAN, "pedestrian_crossing", {"s": 60.0, "trigger_dist": -1.0, "speed": 1.0, "side": 1.0})  # fmt: skip
    sc = Scenario("t", 0, route, None, (), 1.0, (parked, ped), (), (), 60.0, 8.0)
    sim = LiteSim(VehicleParams(), LongitudinalMap())
    obs = sim.reset(sc)
    assert {o.id for o in obs.objects} == {2} and {o.id for o in sim.ground_truth()} == {2, 3}
    for _ in range(140):  # ego coasts past x ~ 40 m
        obs, _ = sim.step(ActuatorCommand(0.0, 0.0, 0.0))
    assert {o.id for o in obs.objects} == {2, 3}
