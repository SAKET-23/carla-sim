"""run_episode: Sim + AutonomyStack + ActionSource -> EpisodeResult (interfaces.md section 11)."""

import time
from dataclasses import dataclass

import numpy as np

from hybrid_av.eval.driving_score import driving_score
from hybrid_av.eval.metrics import (
    cross_track_rmse,
    heading_rmse_deg,
    max_lat_accel_ratio,
    solve_time_percentiles,
    steering_jerk_rms,
)
from hybrid_av.features.spec import I_CROSS_VEH_TTC, I_LEAD_TTC
from hybrid_av.geometry import wrap_angle
from hybrid_av.mpc.qp import DIAG_FAMILIES
from hybrid_av.rl.expert import ActionSource
from hybrid_av.sim.base import Scenario, Sim
from hybrid_av.sim.litesim.lanes import LaneSet
from hybrid_av.sim.litesim.occlusion import first_visible_t
from hybrid_av.sim.litesim.rules import ego_box_offset
from hybrid_av.stack import AutonomyStack

POLICY_PERIOD = 2  # steps (10 Hz)
_STATUS = {"solved": 0, "solved_inaccurate": 1, "fallback_shift": 2, "fallback_brake": 3, "hold": 4}
FALLBACK_CODES = (2, 3)  # 4 (hold) is not a fallback
_SLACK_EPS = 1e-3
DIAG_KEYS = ("iter", "hit_cap") + tuple(f"{a}_{f}" for a in ("act", "dual") for f in DIAG_FAMILIES)
INFRACTION_KEYS = (
    "collision_pedestrian",
    "collision_vehicle",
    "collision_static",
    "red_light",
    "stop_sign",
    "off_road_m",
    "timeout",
    "blocked",
)


@dataclass
class EpisodeResult:
    scenario: str
    seed: int
    route_completion: float
    infractions: dict[str, int]
    driving_score: float
    cross_track_rmse: float
    heading_rmse_deg: float
    steering_jerk_rms: float
    mpc_solve_ms_p50: float
    mpc_solve_ms_p99: float
    mpc_fallbacks: int
    mpc_hold_ticks: int
    slack_friction_steps: int
    max_lat_accel_ratio: float
    min_ttc: float
    deadlock: bool
    duration: float
    trace: dict[str, np.ndarray]


def course_error(ego, route, route_s: float) -> float:
    """Direction of travel (psi + atan2(vy, vx)) minus the route tangent at the projected s, wrapped."""
    # below 0.5 m/s atan2(vy, vx) is meaningless: fall back to body heading
    beta = np.arctan2(ego.vy, ego.vx) if np.hypot(ego.vx, ego.vy) >= 0.5 else 0.0
    return wrap_angle(ego.psi + beta - np.interp(route_s, route.s, route.psi))


def _ttc_min(feats, vx: float) -> float:
    """Lead TTC, and cross TTC only when the ego reaches the conflict point with the vehicle (metrics.md §8)."""
    ttc, cross = feats.raw[I_LEAD_TTC], feats.raw[I_CROSS_VEH_TTC]
    if abs(feats.cross_dist_conflict / max(vx, 0.1) - cross) <= 1.5:
        ttc = min(ttc, cross)
    return ttc


_DIAG_RANGE = 40.0  # m, nearest-object diagnostic columns (G2 s16 route 8: what the MPC dodged at a junction)


def _nearest_object(obs, rng: float) -> dict:
    """Nearest object within `rng` of the ego, position and velocity in the ego frame (nan if none)."""
    e = obs.ego
    c, s = np.cos(e.psi), np.sin(e.psi)
    best = min(obs.objects, key=lambda o: np.hypot(o.x - e.x, o.y - e.y), default=None)
    if best is None or np.hypot(best.x - e.x, best.y - e.y) > rng:
        return dict.fromkeys(("obj_dx", "obj_dy", "obj_vx", "obj_vy"), np.nan)
    dx, dy = best.x - e.x, best.y - e.y
    return {
        "obj_dx": c * dx + s * dy, "obj_dy": -s * dx + c * dy,
        "obj_vx": c * best.vx + s * best.vy, "obj_vy": -s * best.vx + c * best.vy,
    }  # fmt: skip


def _actor_columns(frames: list[list]) -> dict[str, np.ndarray]:
    """Per-tick actor poses as NaN-padded (N, A) arrays, one column per object id (for the BEV video)."""
    ids = sorted({o.id for objs in frames for o in objs})
    f32 = np.float32
    xy = np.full((len(frames), len(ids), 2), np.nan, f32)
    yaw, lw = np.full((len(frames), len(ids)), np.nan, f32), np.full((len(frames), len(ids), 2), np.nan, f32)
    for i, objs in enumerate(frames):
        for o in objs:
            j = ids.index(o.id)
            xy[i, j], yaw[i, j], lw[i, j] = (o.x, o.y), o.yaw, (o.length, o.width)
    return {"actors_xy": xy, "actors_yaw": yaw, "actors_lw": lw}


_ACT_FIELDS = ("x", "y", "yaw", "vx", "vy", "length", "width")


def _all_actor_columns(frames: list[list]) -> dict[str, np.ndarray]:
    """`act<id>_<field>` per-tick columns (NaN where the actor does not exist), ground truth incl. hidden actors."""
    ids = sorted({o.id for objs in frames for o in objs})
    cols = {f"act{i}_{f}": np.full(len(frames), np.nan, np.float32) for i in ids for f in _ACT_FIELDS}
    for k, objs in enumerate(frames):
        for o in objs:
            for f in _ACT_FIELDS:
                cols[f"act{o.id}_{f}"][k] = getattr(o, f)
    return cols


def run_episode(
    sim: Sim,
    scenario: Scenario,
    stack: AutonomyStack,
    source: ActionSource,
    record_activations=None,
    on_tick=None,
) -> EpisodeResult:
    if record_activations is not None:
        raise NotImplementedError("activation recording needs the Phase 3 CompactPolicy")
    obs = sim.reset(scenario)
    route = sim.route()
    stack.reset(route, scenario.lanes)
    inf = dict.fromkeys(INFRACTION_KEYS, 0)
    rows: dict[str, list] = {}
    action = None
    actors: list[list] = []
    truth: list[list] = []
    ground_truth = getattr(sim, "ground_truth", None)  # LiteSim lists hidden actors too
    k = 0
    t_prev = None  # wall time of the previous tick start
    while True:
        t_now = time.perf_counter()
        tick_ms, t_prev = (np.nan if t_prev is None else (t_now - t_prev) * 1e3), t_now
        obs_now = obs
        truth_now = list(ground_truth() if ground_truth else obs_now.objects)  # pre-step, like obs_now
        delta_meas = getattr(
            sim, "measured_delta", lambda: np.nan
        )()  # CARLA: measured front wheels; LiteSim: none
        feats = stack.features(obs)
        is_policy = k % POLICY_PERIOD == 0
        if is_policy:
            action = source(feats.z, feats)
        out = stack.act(obs, action, feats)
        if on_tick is not None:  # evidence recorder: sees the pre-step observation and the stack output
            on_tick(k, obs_now, truth_now, out)
        cmd, ego = out.command, obs.ego
        row = {
            "t": ego.t, "x": ego.x, "y": ego.y, "psi": ego.psi, "vx": ego.vx, "vy": ego.vy, "r": ego.r,
            "delta": out.control.delta, "delta_meas": delta_meas, "ax": out.control.ax,
            "steer": cmd.steer, "throttle": cmd.throttle, "brake": cmd.brake,
            "alpha_v": action.alpha_v, "delta_y": action.delta_y, "brake_flag": action.brake,
            "mu_true": obs.friction_true, "mu_est": feats.mu_est,
            "cross_track": feats.lateral - action.delta_y,
            "heading_err": course_error(ego, route, feats.route_s),
            "route_s": feats.route_s, "mpc_status": _STATUS[out.mpc.status],
            "solve_ms": out.mpc.solve_time * 1e3, "tick_ms": tick_ms,  # wall time since the previous tick start
            "slack_f": out.mpc.slack_friction_max, "slack_o": out.mpc.slack_obstacle_max,
            "ttc_min": _ttc_min(feats, ego.vx),
            "policy_step": is_policy,
            **_nearest_object(obs, _DIAG_RANGE),
        }  # fmt: skip
        if getattr(stack.mpc, "diagnostics", False):  # off by default: the trace keeps its columns
            d = out.mpc.diag or {}
            row.update({f"mpc_{k}": d.get(k, 0) for k in DIAG_KEYS}, fb_level=out.level, aeb=out.aeb)
        obs, info = sim.step(cmd)
        collision = info.collision != "none"
        events = {
            f"collision_{info.collision}": collision,
            "red_light": info.red_light_violation,
            "stop_sign": info.stop_sign_violation,
            "off_road_m": info.off_road,  # code only; the distance is accumulated below
        }
        for key, hit in events.items():
            if hit and key != "off_road_m":
                inf[key] += 1
        if info.off_road:
            inf["off_road_m"] += ego.vx * sim.dt
        row["infraction"] = next((i + 1 for i, key in enumerate(INFRACTION_KEYS) if events.get(key)), 0)
        for key, v in row.items():
            rows.setdefault(key, []).append(v)
        rows.setdefault("z", []).append(feats.z)
        actors.append(list(obs_now.objects))
        truth.append(truth_now)
        final = obs  # post-step state; the last loop value is the contact pose
        k += 1
        if info.route_completed or info.route_deviation or info.blocked or info.timeout or collision:
            break
    inf["timeout"] = int(info.timeout and not info.route_completed)
    inf["blocked"] = int(info.blocked)
    tr = {key: np.asarray(v) for key, v in rows.items()}
    tr["z"] = tr["z"].astype(np.float32)
    tr["policy_step"] = tr["policy_step"].astype(bool)
    tr["mpc_status"] = tr["mpc_status"].astype(np.int8)
    tr["infraction"] = tr["infraction"].astype(np.int8)
    cols = _actor_columns([*actors, list(final.objects)])
    tr.update({key: v[:-1] for key, v in cols.items()})
    tr.update({f"final_{key}": v[-1] for key, v in cols.items()})  # post-step actors (contact frame)
    fe, p = final.ego, stack.params
    tr["final_pose"] = np.array([fe.t, fe.x, fe.y, fe.psi])  # the rows above are pre-step states
    tr["ego_box"] = np.array([p.length, p.width, ego_box_offset(p)])  # length, width, centre offset from CG
    tr.update(_all_actor_columns(truth))
    occ = [a.id for a in scenario.actors if a.kind in ("parked", "static_obstacle")]
    tr["occluder_ids"] = np.array(occ, int)
    tr["right_of_way_ids"] = np.array([a.id for a in scenario.actors if a.params.get("right_of_way")], int)
    fv = first_visible_t(tr)  # per non-occluder actor; NaN = never visible
    tr["fv_ids"], tr["fv_t"] = (
        np.array(list(fv), int),
        np.array([np.nan if t is None else t for t in fv.values()]),
    )
    tr["route_xy"] = np.column_stack([route.x, route.y])  # once per episode, not per tick
    if scenario.lanes != (0, 0):
        tr["lane_edges_xy"] = LaneSet(route, *scenario.lanes).edge_lines()  # for the BEV video
    completion = 1.0 if info.route_completed else min(1.0, info.route_s / route.length)
    live = tr["mpc_status"] != _STATUS["hold"]  # hold ticks do not call the solver
    p = solve_time_percentiles(tr["solve_ms"][live] if live.any() else tr["solve_ms"])
    return EpisodeResult(
        scenario=scenario.name,
        seed=scenario.seed,
        route_completion=completion,
        infractions=inf,
        driving_score=driving_score(completion, inf, route.length),
        cross_track_rmse=cross_track_rmse(tr["cross_track"]),
        heading_rmse_deg=heading_rmse_deg(tr["heading_err"]),
        steering_jerk_rms=steering_jerk_rms(tr["delta"], sim.dt),
        mpc_solve_ms_p50=p["p50"],
        mpc_solve_ms_p99=p["p99"],
        mpc_fallbacks=int(np.isin(tr["mpc_status"], FALLBACK_CODES).sum()),
        mpc_hold_ticks=int(np.sum(tr["mpc_status"] == _STATUS["hold"])),
        slack_friction_steps=int(np.sum(tr["slack_f"] > _SLACK_EPS)),
        max_lat_accel_ratio=max_lat_accel_ratio(tr["vx"], tr["r"], tr["mu_true"]),
        min_ttc=float(np.min(tr["ttc_min"])),
        deadlock=bool(info.blocked or (completion < 1 and info.timeout and tr["vx"][-1] < 0.1)),
        duration=info.sim_time,
        trace=tr,
    )
