import numpy as np

from hybrid_av.planning.route import RouteBuilder
from hybrid_av.sim.base import Scenario, ScriptedActor
from hybrid_av.sim.litesim.actors import ActorManager
from hybrid_av.sim.triggers import ScriptStep, Trigger
from hybrid_av.types import EgoState, ObjectClass

R = RouteBuilder.straight(400, 13.89)
EGO = EgoState(0, 0, 0, 0, 10, 0, 0)


def _mgr(actors, junction_s=(), seed=0):
    sc = Scenario("t", seed, R, None, (), 1.0, actors, (), junction_s, 600, 10)
    return ActorManager(sc, R, np.random.default_rng(seed))


def test_lead_brake_event():
    m = _mgr(
        (
            ScriptedActor(
                1,
                ObjectClass.CAR,
                "lead",
                {"s0": 30, "v_cruise": 10, "brake_t": 2.0, "brake_to": 0.0, "brake_decel": 4.0},
            ),
        )
    )
    speeds = [np.hypot(o.vx, o.vy) for o in (m.step(k * 0.05, 0.05, EGO, 0.0)[0] for k in range(120))]
    assert abs(speeds[30] - 10) < 1e-6 and speeds[-1] == 0.0 and min(np.diff(speeds)) >= -4.0 * 0.05 - 1e-9


def test_cross_stream_gap_statistics():
    m = _mgr(
        (
            ScriptedActor(
                2,
                ObjectClass.CAR,
                "cross_stream",
                {
                    "junction_index": 0,
                    "direction": 1,
                    "speed": 10,
                    "gap_mean": 3.5,
                    "gap_min": 2.5,
                    "path_offset": 3.0,
                },
            ),
        ),
        junction_s=((100.0, 110.0),),
    )
    gaps = m.sample_gaps(0, 4000)  # exposed for testing: next 4000 headways of stream 0
    assert gaps.min() >= 2.5 and abs(gaps.mean() - 3.5) < 0.1


def test_pedestrian_triggered_and_parked_static():
    m = _mgr(
        (
            ScriptedActor(
                3,
                ObjectClass.PEDESTRIAN,
                "pedestrian_crossing",
                {"s": 60, "trigger_dist": 30, "speed": 1.2, "side": 1},
            ),
            ScriptedActor(
                4, ObjectClass.CAR, "parked", {"s": 80, "lateral": -3.0, "length": 4.5, "width": 1.9}
            ),
        )
    )
    first = m.step(0.0, 0.05, EGO, 0.0)
    assert first[0].vy == 0.0  # ego 60 m away: pedestrian waits
    walking = m.step(0.05, 0.05, EgoState(0, 35, 0, 0, 10, 0, 0), 35.0)
    assert abs(np.hypot(walking[0].vx, walking[0].vy) - 1.2) < 1e-9 and walking[1].vx == 0.0 == walking[1].vy


def test_seeded():
    cs = (
        ScriptedActor(
            2,
            ObjectClass.CAR,
            "cross_stream",
            {
                "junction_index": 0,
                "direction": 0,
                "speed": 10,
                "gap_mean": 3.5,
                "gap_min": 2.5,
                "path_offset": 3.0,
            },
        ),
    )
    a, b = _mgr(cs, ((100.0, 110.0),), seed=5), _mgr(cs, ((100.0, 110.0),), seed=5)
    ra = [a.step(k * 0.05, 0.05, EGO, 0.0) for k in range(200)]
    assert ra == [b.step(k * 0.05, 0.05, EGO, 0.0) for k in range(200)] and any(len(x) > 0 for x in ra)


def test_lead_keeps_moving_past_route_end():
    m = _mgr(
        (
            ScriptedActor(
                1,
                ObjectClass.CAR,
                "lead",
                {"s0": 390, "v_cruise": 10, "brake_t": -1.0, "brake_to": 0.0, "brake_decel": 1.0},
            ),
        )
    )
    xs = [m.step(k * 0.05, 0.05, EGO, 0.0)[0].x for k in range(60)]
    assert xs[-1] > R.length + 10 and np.all(np.diff(xs) > 0)  # drives off the end instead of parking on it


def test_lead_recovers_after_brake_hold():
    m = _mgr(
        (
            ScriptedActor(
                1,
                ObjectClass.CAR,
                "lead",
                {
                    "s0": 30,
                    "v_cruise": 10,
                    "brake_t": 1.0,
                    "brake_to": 2.0,
                    "brake_decel": 4.0,
                    "brake_hold": 2.0,
                },
            ),
        )
    )
    v = [np.hypot(o.vx, o.vy) for o in (m.step(k * 0.05, 0.05, EGO, 0.0)[0] for k in range(400))]
    assert min(v) == 2.0 and abs(v[-1] - 10) < 1e-9
    assert abs(v[int(4.0 / 0.05)] - 2.0) < 1e-9  # still holding at t = 4 s (reached at 3 s, hold ends 5 s)


def _two_lane_stream():
    return _mgr(
        (
            ScriptedActor(
                2,
                ObjectClass.CAR,
                "cross_stream",
                {
                    "junction_index": 0,
                    "direction": 0,
                    "speed": 10,
                    "gap_mean": 3.5,
                    "gap_min": 2.5,
                    "path_offset": 3.0,
                },
            ),
        ),
        junction_s=((100.0, 110.0),),
    )


def test_cross_traffic_ids_unique_across_lanes_and_stable():
    def run():
        m, seen = _two_lane_stream(), []
        for k in range(600):
            ids = [o.id for o in m.step(k * 0.05, 0.05, EGO, 0.0)]
            assert len(ids) == len(set(ids)), f"duplicate ids at step {k}: {sorted(ids)}"
            seen.append(ids)
        return seen

    first = run()
    assert len({i for ids in first for i in ids}) > max(len(ids) for ids in first)  # cars come and go
    assert run() == first  # same seed, same ids


def test_static_obstacle_is_stationary_at_lateral_offset():
    a = ScriptedActor(
        5, ObjectClass.CAR, "static_obstacle", {"s": 50, "lateral": 3.5, "length": 4.5, "width": 1.9}
    )
    o = _mgr((a,)).step(0.0, 0.05, EGO, 0.0)[0]
    assert (o.x, o.y, o.vx, o.vy) == (50.0, 3.5, 0.0, 0.0)


def test_scripted_pedestrian_walks_on_time_trigger():
    ped = ScriptedActor(
        3, ObjectClass.PEDESTRIAN, "pedestrian_crossing", {"s": 60, "speed": 1.2, "side": 1},
        (ScriptStep(Trigger("time", 1.0), "walk", {}),),
    )  # fmt: skip
    m = _mgr((ped,))
    speeds = [np.hypot(o.vx, o.vy) for o in (m.step(k * 0.05, 0.05, EGO, 59.0)[0] for k in range(40))]
    assert (
        speeds[19] == 0.0 and abs(speeds[20] - 1.2) < 1e-9
    )  # t >= 1.0 at the 21st step; ego 1 m away does not trigger


def test_scripted_walk_on_ego_dist_of_actor():
    ped = ScriptedActor(
        3, ObjectClass.PEDESTRIAN, "pedestrian_crossing", {"s": 100, "speed": 1.0, "side": -1},
        (ScriptStep(Trigger("ego_dist", 30.0, 3), "walk", {"speed": 2.0}),),
    )  # fmt: skip
    m = _mgr((ped,))
    far = m.step(0.0, 0.05, EGO, 60.0)[0]
    near = m.step(0.05, 0.05, EGO, 70.0)[0]  # gap 30
    assert far.vy == 0.0 and abs(np.hypot(near.vx, near.vy) - 2.0) < 1e-9  # the step's params override speed


def test_scripted_lead_brakes_once_then_goes():
    lead = ScriptedActor(
        1, ObjectClass.CAR, "lead", {"s0": 30, "v_cruise": 10, "brake_t": -1.0, "brake_to": 0.0, "brake_decel": 1.0},
        (ScriptStep(Trigger("time", 1.0), "brake", {"to": 2.0, "decel": 4.0}),
         ScriptStep(Trigger("time", 4.0), "go", {})),
    )  # fmt: skip
    m = _mgr((lead,))
    v = [np.hypot(o.vx, o.vy) for o in (m.step(k * 0.05, 0.05, EGO, 0.0)[0] for k in range(120))]
    assert v[19] == 10.0 and abs(v[59] - 2.0) < 1e-9  # 8 m/s at 4 m/s^2: done after 2 s (steps 20-59)
    assert min(np.diff(v[:60])) >= -4.0 * 0.05 - 1e-9 and v[-1] > 2.0  # then "go" recovers towards cruise


def test_oncoming_stream_flows_against_the_route():
    s = ScriptedActor(
        5, ObjectClass.CAR, "oncoming_stream", {"s": 200, "lateral": 3.5, "speed": 10, "gap_mean": 3.5, "gap_min": 2.5},
    )  # fmt: skip
    m = _mgr((s,))
    objs = m.step(0.0, 0.05, EGO, 0.0)
    assert objs and all(abs(o.vx + 10) < 1e-9 and abs(o.y - 3.5) < 1e-9 for o in objs)  # flowing at t = 0, -x
    first = {o.id: o.x for o in objs}
    later = {o.id: o.x for o in m.step(0.05, 0.05, EGO, 0.0)}
    assert all(abs(later[i] - (x - 0.5)) < 1e-9 for i, x in first.items() if i in later)


def _cutter(script=(), t_cut=1.0):
    p = {"s0": 20.0, "v": 10.0, "lane": 1.0, "t_cut": t_cut, "t_lc": 2.0}
    return ScriptedActor(7, ObjectClass.CAR, "cut_in", p, script)


def test_cut_in_lateral_blend_2s():
    m = _mgr((_cutter(),))
    ys = [m.step(k * 0.05, 0.05, EGO, 0.0)[0] for k in range(80)]  # state at t = 0.05 ... 4.0
    assert abs(ys[18].y - 3.5) < 1e-9  # t = 0.95: still in its lane (offset = lane width)
    assert abs(ys[39].y - 1.75) < 1e-9  # t = 2.0, halfway through the 2 s blend
    assert abs(ys[59].y) < 1e-9 and abs(ys[79].y) < 1e-9  # t = 3.0: in the route lane, stays
    assert (
        abs(ys[39].vy - (-1.75)) < 1e-9 and ys[59].vy == 0.0
    )  # reported lateral speed = motion (-lw / t_lc)


def test_cut_in_script_step_starts_the_blend():
    step = ScriptStep(Trigger("time", 2.0), "cut_in", {})
    m = _mgr((_cutter((step,), t_cut=99.0),))
    ys = [m.step(k * 0.05, 0.05, EGO, 0.0)[0].y for k in range(120)]
    assert abs(ys[39] - 3.5) < 1e-9 and abs(ys[59] - 1.75) < 1e-9 and abs(ys[79]) < 1e-9  # blend 2.0 -> 4.0 s
