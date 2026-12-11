"""features -> reference -> MPC -> actuator command (Plan/02-system-design/interfaces.md section 8)."""

from dataclasses import dataclass, replace
from typing import Literal

import numpy as np

from hybrid_av.features.extractor import BUMPER_EXTRA, MOVING, SAME_DIR, FeatureExtractor, FeatureFrame, _heading
from hybrid_av.geometry import wrap_angle
from hybrid_av.features.spec import I_INTERSECTION_GAP, I_LEAD_DIST
from hybrid_av.mapping.config import MappingConfig
from hybrid_av.mapping.costmap import build_costmap
from hybrid_av.mapping.dynamic import points_in_boxes
from hybrid_av.mapping.voxel_grid import VoxelGrid
from hybrid_av.mpc.controller import BicycleMPC, MPCConfig, MPCResult, Reference
from hybrid_av.mpc.corridor import corridor_from_trajectory, reference_from_trajectory
from hybrid_av.mpc.nmpc import BicycleNMPC, NMPCConfig
from hybrid_av.planning.behavior import BehaviorConfig, BehaviorPlanner
from hybrid_av.planning.lane_graph import LaneGraph
from hybrid_av.planning.lattice import FrenetPlanner, LatticeConfig
from hybrid_av.planning.reference import ReferenceConfig, ReferenceGenerator
from hybrid_av.planning.route import Route, RouteBuilder
from hybrid_av.planning.world_model import WorldModel
from hybrid_av.prediction.blend import PredictionConfig, predict_objects
from hybrid_av.prediction.pedestrian import PedestrianConfig, predict_pedestrian
from hybrid_av.safety.aeb import AebConfig, AebState, aeb, objects_from_ground_truth
from hybrid_av.safety.fallback import FallbackConfig, FallbackSelector, controlled_stop
from hybrid_av.safety.supervisor import SupervisorOutput
from hybrid_av.sim.litesim.lanes import LaneSet
from hybrid_av.sim.litesim.lidar2d import lidar2d
from hybrid_av.types import (
    ActuatorCommand,
    Control,
    Hypothesis,
    LanePlan,
    LaneSegment,
    LocalTrajectory,
    Maneuver,
    ObjectClass,
    ObjectState,
    Observation,
    OddStatus,
    PolicyAction,
    PredictedObject,
    TrackDetail,
    TrafficLightState,
)
from hybrid_av.vehicle.actuation import AccelFeedback, LongitudinalMap, control_to_actuator
from hybrid_av.vehicle.params import TyreParams, VehicleParams

_CORRIDOR_AHEAD = 80.0  # m
_CORRIDOR_MARGIN = 0.5  # m added to the ego half-width
HOLD_SPEED = 0.5  # m/s: below this a stop request holds the car (about one MPC step of braking from here)
PULL_DELAY_S = 3.0  # s, MRM start to the first lane change
PULL_MARGIN_M = 5.0  # m of road beyond the minimum lane-change length that must remain after the wait
JUNCTION_STOP_M = (
    2.0  # m, front bumper short of the junction entry (the cross car's swept edge is ~0.7 m before it)
)
JUNCTION_STOP_DECEL = 3.0  # m/s2: a stop needing more than this is not attempted
_YIELD_ALPHA = 0.3  # speed multiplier below which the policy is stopping
_GAP_STOP_DECEL, _GAP_STOP_LAG_S = (
    1.45,
    0.3,
)  # m/s2 the MPC realises, s of lag: when is the junction line still reachable
GAP_WITHDRAW_MARGIN_S = (
    0.8  # s: hysteresis, a go is withdrawn below this while the ego can still stop at the line
)
GAP_SPINUP_S = (
    0.5  # s after the go in which the launch delay counts down; a still-stalled ego gets it back in full
)
GAP_MARGIN_S = 1.0  # s, slack between the cross car's FRONT arriving and the launch's clear time
GAP_LAUNCH_DELAY_S = (
    0.25  # s, brake release to first motion (fitted on 7 launches, 6 s, with gap_accept_a = 1.45)
)
GAP_WAIT_V, GAP_WAIT_M = (
    1.0,
    10.0,
)  # m/s, m: the gap test runs only while waiting at the line (creeping or stopped)
OCC_MARGIN_M = 2.0  # m kept clear short of the zone a parked car hides
OCC_CREEP = 4.0  # m/s floor of the occlusion cap while beside the occluder
_OCC_LAT = 2.5  # m, a box whose centre is at most this far outside the lane edge can hide a road user
_PED_PATH_S = 3.0  # s, horizon of the pedestrian's predicted path
_PED_SLACK_S = 1.0  # s, the path must be in the lane this long (or less) after the ego could arrive
_PED_RADIUS = 0.3  # m, pedestrian body radius
_PED_NEAR = 2.5  # m, a pedestrian this close to the lane edge may step out unannounced: creep past it
HOLD_BRAKE = 0.5  # brake held at standstill
CROSS_STOP_DECEL, CROSS_STOP_LAG_S = 4.0, 0.3  # m/s2, s: a crossing car is yielded to only if this stops the ego short
CROSS_STOP_M = 1.0  # m, bumper short of the crossing car's lane
CROSS_LAUNCH_A, CROSS_MARGIN_S = 1.0, 0.5  # m/s2 the ego is assumed to gain, s of margin between the two occupancy windows
_CROSS_T = np.arange(0.0, 8.05, 0.1)
_EXTEND_M = 150.0  # straight continuation past the route end so the lattice never plans off the route
_PRED_RANGE = 100.0  # m, ground-truth objects farther than this get no constant-velocity prediction
_MOUNT_Z = 1.9  # m, lidar2d's default sensor height
_T31 = np.arange(31) * 0.1
_STOP_LEAD_M = 10.0  # m beyond the comfortable braking distance at which a stop point reaches the lattice
_RESET_M, _RESET_V = (
    1.5,
    3.0,
)  # m, m/s: planning restarts from the measured state beyond this distance from the plan


def wait_decel(v: float, t_left: float, a_after: float, req, a_max: float) -> float:
    """Largest deceleration in [0, a_max] such that, when t_left has passed, the stop point v_w^2/(2 a_after) (a_after
    is the deceleration the MRM uses once the lane change may start) still holds the lane change: >= req(v_w)."""
    ok = lambda a: (v - a * t_left) ** 2 / (2 * a_after) >= req(v - a * t_left)
    if ok(a_max):
        return a_max
    lo, hi = 0.0, a_max  # shortcut: ok(0) is not checked, a coast is the floor (never accelerate)
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if ok(mid) else (lo, mid)
    return lo


@dataclass
class StackOutput:
    command: ActuatorCommand
    control: Control
    action: PolicyAction
    features: FeatureFrame
    mpc: MPCResult
    reference: Reference
    trajectory: LocalTrajectory | None = (
        None  # frenet mode: the (possibly 0.05 s old) trajectory the reference reads
    )
    level: int = 0  # safety=True: fallback level 0..3
    aeb: bool = False  # safety=True: the AEB overrode the command


def _extend(route: Route, length: float) -> Route:
    """The route plus a straight continuation along its last heading (spacing 0.5 m)."""
    ds = 0.5 * np.arange(1, int(length / 0.5) + 1)
    n = len(ds)
    ext = lambda a, v: np.concatenate([a, np.full(n, v)])
    x = np.concatenate([route.x, route.x[-1] + ds * np.cos(route.psi[-1])])
    y = np.concatenate([route.y, route.y[-1] + ds * np.sin(route.psi[-1])])
    return Route(
        np.concatenate([route.s, route.s[-1] + ds]), x, y, ext(route.psi, route.psi[-1]), ext(route.kappa, 0.0),
        ext(route.speed_limit, route.speed_limit[-1]), ext(route.lane_width, route.lane_width[-1]),
    )  # fmt: skip


def _cv_predictions(objects: tuple[ObjectState, ...], ego) -> tuple[PredictedObject, ...]:
    """One constant-velocity hypothesis (prob 1) per ground-truth object. shortcut: PredictedObject has no stamp, so
    solve reads ego.t; fine while they are built from this tick's objects, X3 must carry the header stamp."""
    return tuple(
        PredictedObject(
            o.id, o.cls, (o.length, o.width, o.height),
            (Hypothesis(1.0, o.x + o.vx * _T31, o.y + o.vy * _T31, np.full(31, o.yaw), np.zeros(31)),),
        )
        for o in objects
        if np.hypot(o.x - ego.x, o.y - ego.y) <= _PRED_RANGE
    )  # fmt: skip


def _lane_frames(route: Route, lanes: tuple[int, int]) -> tuple[dict[int, Route], LaneGraph | None]:
    """Routes (the planning frames) per lane id, and the lane graph when there is more than one lane. Lane id = k + n_right
    for LaneSet index k (0 = the scenario route, +k left)."""
    ext = _extend(route, _EXTEND_M)
    if lanes == (0, 0):
        return {0: ext}, None
    n_left, n_right = lanes
    ls, segs, routes = LaneSet(ext, n_left, n_right), {}, {}
    for k in range(-n_right, n_left + 1):
        i = k + n_right
        idx = np.unique(np.append(np.arange(0, len(ext.s), 4), len(ext.s) - 1))  # 2 m spacing
        center = np.array([ls.pose(float(ext.s[j]), k)[:2] for j in idx])
        lim, lw = float(ext.speed_limit[0]), ext.lane_width[idx]
        segs[i] = LaneSegment(i, 0, -k, center, lw, lim, "driving", k < n_left, k > -n_right)
        routes[i] = ext if k == 0 else RouteBuilder.from_waypoints(center, lim, lw)
    import networkx as nx

    g = nx.DiGraph()
    g.add_nodes_from(segs)
    for i in segs:
        for j, kind in ((i + 1, "lane_change_left"), (i - 1, "lane_change_right")):
            if j in segs:
                g.add_edge(i, j, kind=kind, length=0.0, cost=0.0)
    return routes, LaneGraph(segs, g)


EXT_TRAJ_MAX_AGE_S = 0.5  # an external trajectory older than this is not used (X6 owns the fallback chain)


def occlusion_speed_cap(d: float, a_comfort: float, margin: float, floor: float) -> float:
    """Speed from which the car stops (at a_comfort) `margin` short of a point `d` ahead; never below `floor`."""
    return max(float(np.sqrt(2 * a_comfort * max(d - margin, 0.0))), floor) if np.isfinite(d) else np.inf


class AutonomyStack:
    plan_every = 2  # frenet mode: planner period in control ticks (2 = 10 Hz at the 20 Hz MPC)

    def __init__(
        self,
        params: VehicleParams,
        lm: LongitudinalMap,
        mpc_cfg: MPCConfig,
        ref_cfg: ReferenceConfig,
        planner: Literal["route", "frenet"] = "route",
        lattice_cfg: LatticeConfig | None = None,
        behavior_cfg: BehaviorConfig | None = None,
        mapping: Literal["off", "local"] = "off",
        tracker=None,
        pred_cfg: PredictionConfig | None = None,
        map_cfg: MappingConfig | None = None,
        junction_yield: bool = False,
        controller: Literal["ltv", "nmpc"] = "ltv",
        safety: bool = False,
        nmpc_cfg: NMPCConfig | None = None,
        occlusion_cap: bool = False,
        friction_cap_mu: float | None = None,
        gap_accept_a: float | None = None,
        accel_fb: bool | None = None,
    ):
        """frenet mode only: `tracker` (anything with track_details(), i.e. Tracker with filter imm) replaces the
        constant-velocity predictions; mapping "local" feeds the lattice a costmap from the voxel grid.
        accel_fb: closed-loop acceleration correction of the MPC's command (AccelFeedback); None = on with a table
        longitudinal map (the identified CARLA car), off with the linear LiteSim map."""
        if controller not in ("ltv", "nmpc"):
            raise ValueError(f"controller must be 'ltv' or 'nmpc', got {controller!r}")
        if controller == "nmpc":
            nmpc_cfg = nmpc_cfg or NMPCConfig()
            mpc_cfg = replace(mpc_cfg, N=nmpc_cfg.N, dt=nmpc_cfg.dt, steer_tau=nmpc_cfg.steer_tau)  # the reference grid is the NMPC's
        self.params, self.lm, self.mpc_cfg, self.ref_cfg = params, lm, mpc_cfg, ref_cfg
        if planner not in ("route", "frenet"):
            raise ValueError(f"planner must be 'route' or 'frenet', got {planner!r}")
        if mapping not in ("off", "local"):
            raise ValueError(f"mapping must be 'off' or 'local', got {mapping!r}")
        if planner == "route" and (mapping == "local" or tracker is not None):
            raise ValueError("mapping and tracker feed the frenet planner only")
        self.planner, self.mapping, self.tracker = planner, mapping, tracker
        self.junction_yield = (
            junction_yield  # route mode: hold the nose JUNCTION_STOP_M short of a junction it must yield at
        )
        self.occlusion_cap = (
            occlusion_cap  # route mode: cap the speed so the car can stop before a parked car's shadow
        )
        self.friction_cap_mu = (
            friction_cap_mu  # route mode: design mu for the curve speed cap while the wet cue is on
        )
        if gap_accept_a is not None and not occlusion_cap:
            raise ValueError("gap_accept_a needs occlusion_cap: the go would ignore a hidden pedestrian")
        self.gap_accept_a = (
            gap_accept_a  # route mode + junction_yield: launch acceleration of the stack's own gap test
        )
        self._go, self._go_until, self._go_t = (
            False,
            0.0,
            0.0,
        )  # gap accepted; nose s where the go lapses; sim time of the go
        self.pred_cfg, self.map_cfg = pred_cfg or PredictionConfig(), map_cfg or MappingConfig()
        self.lattice_cfg, self.behavior_cfg = lattice_cfg or LatticeConfig(), behavior_cfg or BehaviorConfig()
        self.ref_gen = ReferenceGenerator(ref_cfg, mpc_cfg)
        self.mpc = (
            BicycleNMPC(params, TyreParams(), nmpc_cfg)
            if controller == "nmpc"
            else BicycleMPC(params, mpc_cfg)
        )
        self.ext_traj = (
            None  # LocalTrajectory from planner_node (mpc_node sets it); stale or None: the route reference
        )
        self.safety, self.selector, self.aeb_cfg, self._aeb = safety, None, AebConfig(), AebState()
        self.last_control = Control(0.0, 0.0)
        self._accel_fb = AccelFeedback(mpc_cfg.dt) if (lm.table_speeds if accel_fb is None else accel_fb) else None
        self.fb_cfg, self.shoulder_lane = (
            FallbackConfig(),
            None,
        )  # shoulder_lane: lane id the pull_over targets
        self._pull_over, self._pull_t0 = False, None  # _pull_t0: sim time the pull_over request began

    def reset(self, route: Route, lanes: tuple[int, int] = (0, 0)) -> None:
        self.route = route
        if self.planner == "frenet":
            self._routes, graph = _lane_frames(route, lanes)
            self._graph, self._k, self.traj = graph, 0, None
            self._frame = graph.nearest_segment(route.x[0], route.y[0], route.psi[0]) if graph else 0
            self.lattice = FrenetPlanner(self.params, self.lattice_cfg)
            m = self.map_cfg
            self._grid = (
                VoxelGrid(m.size_xyz, m.res, m.origin_z, m.l_occ, m.l_free, m.l_min, m.l_max, m.decay)
                if self.mapping == "local"
                else None
            )
            self.behavior = BehaviorPlanner(self.behavior_cfg, graph)
        if hasattr(self, "extractor"):
            self.extractor.reset(route)
        else:
            self.extractor = FeatureExtractor(self.params, route)
        self.mpc.reset()
        self.last_control = Control(0.0, 0.0)
        if self._accel_fb:
            self._accel_fb.reset()
        self._d_real = 0.0  # steer_tau: modelled realised wheel angle
        self._go, self._go_until, self._go_t = False, 0.0, 0.0
        if self.safety:
            self.selector, self._aeb = FallbackSelector(self.params, self.fb_cfg), AebState()

    def features(self, obs: Observation) -> FeatureFrame:
        return self.extractor.extract(obs, self.last_control, self.mpc_cfg.dt)

    def act(
        self,
        obs: Observation,
        action: PolicyAction,
        features: FeatureFrame | None = None,
        sup: SupervisorOutput | None = None,
        mu_odd: float | None = None,
    ) -> StackOutput:
        """`sup` None is the legacy path. With a supervisor output: speed_scale scales the target speed, headway_scale
        the behaviour headway, and an in-lane stop (variant in_lane_stop: MRM_IMMEDIATE and STOPPED carry it) replaces the command by X6's
        controlled stop at a_stop(min(mu_est, mu_odd))."""
        if sup is None:
            return self._safe(self._act(obs, action, features), obs, mu_odd)
        if (
            mu_odd is not None
        ):  # the ODD's friction (LiteSim: the true one) caps what the MPC and the planner assume;
            features = features or self.features(
                obs
            )  # the estimator starts at its prior 1.0 and converges slowly
            features = replace(features, mu_est=min(features.mu_est, mu_odd))
        if sup.speed_scale != 1.0:
            action = replace(action, alpha_v=action.alpha_v * sup.speed_scale)
        self._pull_over = sup.mrm_variant == "pull_over"
        if not self._pull_over:
            self._pull_t0 = None
        elif self._pull_t0 is None:
            self._pull_t0 = obs.ego.t
        if self.planner == "frenet":
            self.behavior.cfg = replace(
                self.behavior_cfg, headway=self.behavior_cfg.headway * sup.headway_scale
            )
        prev = self.last_control
        out = self._act(obs, action, features)
        if sup.mrm_variant != "in_lane_stop":  # MRM_IMMEDIATE and STOPPED always carry it
            return self._safe(out, obs, mu_odd)
        ego, mu = obs.ego, min(out.features.mu_est, 1.0 if mu_odd is None else mu_odd)
        route = self._routes[self._frame] if self.planner == "frenet" else self.route  # the lane being driven
        u = controlled_stop(ego, route, prev, mu, self.fb_cfg, self.params)
        cmd = self._override(u, ego.vx)
        self.last_control = u
        return replace(out, command=cmd, control=u)

    def _override(self, u: Control, vx: float) -> ActuatorCommand:
        """A stop/fallback control: feedforward only, and the correction freezes for the next tick."""
        if self._accel_fb:
            self._accel_fb.override()
        return control_to_actuator(u, vx, self.params, self.lm)

    def _solve(self, *args, **kw) -> MPCResult:
        """safety: a solver exception becomes a failed result for the fallback chain; an engaged AEB is a brake request."""
        if not self.safety:
            return self.mpc.solve(*args, **kw)
        kw["brake_request"] = kw.get("brake_request", False) or self._aeb.engaged
        try:
            return self.mpc.solve(*args, **kw)
        except Exception:  # noqa: BLE001 - any solver failure is a fallback case
            nan = np.full((self.mpc_cfg.N + 1, 6), np.nan)
            return MPCResult(Control(np.nan, np.nan), "fallback_shift", 0.0, nan, 0.0, 0.0, 0.0)

    def _safe(self, out: StackOutput, obs: Observation, mu_odd: float | None) -> StackOutput:
        """controller -> FallbackSelector -> AEB brake override (steering untouched), mu = min(mu_est, mu_odd)."""
        if not self.safety:
            return out
        ego, res, traj = obs.ego, out.mpc, self.traj if self.planner == "frenet" else None
        mu = min(out.features.mu_est, 1.0 if mu_odd is None else mu_odd)
        level, u = self.selector.step(
            result=res, compute_s=res.solve_time, traj_age_s=None if traj is None else ego.t - traj.t0,
            ego=ego, mu_hat=mu, traj=traj, route=self._routes[self._frame] if traj is not None else self.route,
        )  # fmt: skip
        cmd = out.command
        if (
            level
        ):  # the fallback's command is what the plant gets: the controller starts its next solve from it
            cmd = self._override(u, ego.vx)
            self.last_control = u
            self.mpc.notify_applied(u)
        objs = objects_from_ground_truth(ego, obs.objects, self.aeb_cfg)
        eng, brake, self._aeb = aeb(
            objs, ego.vx, mu, self._aeb, self.aeb_cfg, u.delta, self.params.L, self.params.width, self.lm
        )  # fmt: skip
        if eng:
            cmd = ActuatorCommand(cmd.steer, 0.0, brake)
            if self._accel_fb:
                self._accel_fb.override()
        return replace(out, command=cmd, control=u, level=level, aeb=eng)

    def _act(self, obs: Observation, action: PolicyAction, features: FeatureFrame | None) -> StackOutput:
        feats = features or self.features(obs)
        if self.planner == "frenet":
            return self._act_frenet(obs, action, feats)
        ext = self.ext_traj  # route mode with an external planner: follow its trajectory while it is fresh
        if ext is not None and obs.ego.t - ext.t0 <= EXT_TRAJ_MAX_AGE_S:
            return self._follow(obs, action, feats, ext, _cv_predictions(obs.objects, obs.ego))
        ego, ctx, dt = obs.ego, obs.context, self.mpc_cfg.dt
        stop_s = feats.stop_s
        if ctx.light_state == TrafficLightState.YELLOW and ctx.dist_to_stop_line < ego.vx**2 / (
            2 * self.ref_cfg.a_lon_comfort
        ):
            stop_s = None  # cannot stop at comfort deceleration: proceed through yellow
        if self.junction_yield and self.gap_accept_a is not None:
            action = self._gap_accept(obs, feats, action, stop_s)
        if self.junction_yield and np.isfinite(feats.dist_to_junction):
            stop_s = self._junction_stop(ego, feats, action, stop_s)
        cross = [c for c in self._crossing_cars(obs, feats.route_s) if c[2] and c[3]]  # conflict and still stoppable
        if cross:
            line = min(c[1] for c in cross) - CROSS_STOP_M
            stop_s = line if stop_s is None else min(stop_s, line)
        if stop_s is not None:
            stop_s -= self.params.a + BUMPER_EXTRA  # line is a bumper position; the reference s is the CG's
        v_hard = (
            np.inf
        )  # a kerb pedestrian's cap is met at up to the brake limit (the oracle brakes that hard)
        if self.occlusion_cap:
            a_c = self.ref_cfg.a_lon_comfort
            d_ped, d_near = self._pedestrian_distance(obs, feats.route_s)
            v_near = occlusion_speed_cap(d_near, a_c, OCC_MARGIN_M, OCC_CREEP)
            v_cap = min(
                occlusion_speed_cap(
                    self._occluder_distance(obs, feats.route_s), a_c, OCC_MARGIN_M, OCC_CREEP
                ),
                occlusion_speed_cap(d_ped, a_c, OCC_MARGIN_M, 0.0),
                v_near,
            )
            v_hard = v_near
            if np.isfinite(v_cap):
                limit = float(self.route.sample(np.array([feats.route_s]))["speed_limit"][0])
                action = replace(action, alpha_v=min(action.alpha_v, v_cap / limit))
            if np.isfinite(d_ped):  # a stop line (the reference may brake harder than comfort for it)
                # the reference ignores a line at or behind s0: inside the margin stop right here instead
                line = max(feats.route_s + d_ped - OCC_MARGIN_M, feats.route_s + ego.vx * dt + 0.1)
                stop_s = line if stop_s is None else min(stop_s, line)
        s0 = feats.route_s + ego.vx * dt  # aligns reference point 0 with the delay-compensated MPC state
        mu_ref = (
            feats.mu_est
        )  # the wet cue only lifts mu_est to its 0.6 prior; the curve cap uses the design value
        if self.friction_cap_mu is not None and obs.wetness:
            mu_ref = min(mu_ref, self.friction_cap_mu)
        ref = self.ref_gen.generate(self.route, ego, s0, action, mu_ref, stop_s, v_hard)
        res = self._solve(
            ego,
            ref,
            feats.mu_est,
            obstacles=self._obstacles(obs, feats.route_s, action.delta_y),
            brake_request=bool(action.brake >= 0.5),
        )
        return self._finish(ego, action, feats, res, ref)

    def _occluder_distance(self, obs: Observation, route_s: float) -> float:
        """Distance along the route from the nose to the rear of the nearest detected static non-pedestrian box beside
        the lane (0 while alongside it, inf if none ahead): a road user can step out from behind it."""
        nose, best = route_s + self.params.a + BUMPER_EXTRA, np.inf
        for o in obs.objects:
            if o.cls == ObjectClass.PEDESTRIAN or np.hypot(o.vx, o.vy) > 0.3:
                continue
            p = self.route.project(o.x, o.y, s_hint=route_s)
            rel = o.yaw - p.heading
            half = (abs(np.cos(rel)) * o.length + abs(np.sin(rel)) * o.width) / 2
            edge = float(self.route.sample(np.array([p.s]))["lane_width"][0]) / 2
            if edge <= abs(p.lateral) <= edge + _OCC_LAT and p.s + half > nose:
                best = min(best, max(p.s - half - nose, 0.0))
        return best

    def _pedestrian_distance(self, obs: Observation, route_s: float) -> tuple[float, float]:
        """(entering, near): distances along the route from the nose to a visible pedestrian (a) whose predicted path (existing
        predictor, its single constant-velocity hypothesis: no road-edge model here) is in the lane no later than
        _PED_SLACK_S after the ego could be there, (b) standing within _PED_NEAR of the lane edge; inf if none."""
        nose, enter, near = route_s + self.params.a + BUMPER_EXTRA, np.inf, np.inf
        for o in obs.objects:
            if o.cls != ObjectClass.PEDESTRIAN:
                continue
            h = predict_pedestrian(
                TrackDetail(o, np.zeros(7), np.eye(7), np.ones(3) / 3, 1.0, False), None, PedestrianConfig()
            )[0]
            for k in range(0, int(_PED_PATH_S / 0.1) + 1, 3):
                p = self.route.project(h.x[k], h.y[k], s_hint=route_s)
                edge = float(self.route.sample(np.array([p.s]))["lane_width"][0]) / 2
                if p.s <= nose - _PED_RADIUS:
                    break
                if k == 0 and abs(p.lateral) - _PED_RADIUS < edge + _PED_NEAR:
                    near = min(near, max(p.s - nose, 0.0))
                if abs(p.lateral) - _PED_RADIUS < edge:
                    if 0.1 * k <= max(p.s - nose, 0.0) / max(obs.ego.vx, 1.0) + _PED_SLACK_S:
                        enter = min(enter, max(p.s - nose, 0.0))
                    break
        return enter, near

    def _stopped_in_zone(self, obs: Observation, nose: float, zone: float) -> bool:
        """A vehicle standing (under 0.1 m/s, so not in `crossings` and not a lead) whose yawed rectangle, sampled every
        0.5 m along its length and over its width, reaches into the lane between the nose and `zone` m ahead: a queue, a
        stalled car with its nose in the lane, a crosswise bus."""
        for o in obs.objects:
            if o.cls == ObjectClass.PEDESTRIAN or np.hypot(o.vx, o.vy) >= 0.1:
                continue
            c, sn = np.cos(o.yaw), np.sin(o.yaw)
            us = np.linspace(-o.length / 2, o.length / 2, int(np.ceil(o.length / 0.5)) + 1)
            for u in us:
                for w in (-o.width / 2, 0.0, o.width / 2):
                    p = self.route.project(o.x + u * c - w * sn, o.y + u * sn + w * c, s_hint=nose)
                    half = float(self.route.sample(np.array([p.s]))["lane_width"][0]) / 2
                    if abs(p.lateral) < half and p.s > nose and p.s - nose < zone:
                        return True
        return False

    @staticmethod
    def _line_reachable(v: float, dist: float) -> bool:
        """The normal junction line (JUNCTION_STOP_M before the entry) can still be stopped at."""
        return _GAP_STOP_LAG_S * v + v**2 / (2 * _GAP_STOP_DECEL) < dist - JUNCTION_STOP_M

    def _gap_accept(
        self, obs: Observation, feats: FeatureFrame, action: PolicyAction, stop_s: float | None
    ) -> PolicyAction:
        """The feature's clear time assumes a constant 2 m/s from rest (twice a real launch), so the merged stream almost
        never offers a gap. While first in line at the entry (speed under GAP_WAIT_V, entry within GAP_WAIT_M) every
        crossing car is tested at its own conflict point (the turn crosses each lane further along): the launch (fitted
        delay, then `gap_accept_a`) must clear it by the car's length and 2 m, GAP_MARGIN_S before the car's FRONT arrives.
        A go can be withdrawn only while the ego can still stop at the normal junction line (JUNCTION_STOP_M before the
        entry), where `_junction_stop` then holds it as before any go; past that it is committed until the nose passes
        the last conflict point (`_go_until`), so the decision made just before that point needs the full margin (the
        0.8 s hysteresis applies only with room left). A held ego is re-tested every tick and an empty junction releases
        it. The launch delay counts down for GAP_SPINUP_S after the go; an ego still not moving then gets it back in full.
        A vehicle standing in the zone blocks the go.
        No go at a red/yellow light or a stop sign, behind a lead car in the zone, or with a pedestrian in or near it."""
        ego, nose = obs.ego, feats.route_s + self.params.a + BUMPER_EXTRA
        if self._go and nose > self._go_until:
            self._go = False
        dist, v, a, dt = feats.dist_to_junction, ego.vx, self.gap_accept_a, self.mpc_cfg.dt
        stoppable = self._line_reachable(v, dist)
        was_go = self._go
        if dist <= GAP_WAIT_M and ((not was_go and v < GAP_WAIT_V) or (was_go and stoppable)):
            self._go = False
            cars = self.extractor.crossings(obs, nose)
            reach = max((c[3] for c in cars), default=0.0) + self.params.length + 2.0
            ped = min(self._pedestrian_distance(obs, feats.route_s))
            blocked = (
                stop_s is not None
                or obs.context.light_state in (TrafficLightState.RED, TrafficLightState.YELLOW)
                or (feats.lead is not None and feats.raw[I_LEAD_DIST] < dist + reach)
                or ped <= dist + reach
                or self._stopped_in_zone(obs, nose, dist + reach)
            )
            elapsed = ego.t - self._go_t
            delay = 0.0 if v >= 0.3 else GAP_LAUNCH_DELAY_S
            if was_go and v < 0.3 and elapsed < GAP_SPINUP_S:
                delay = max(GAP_LAUNCH_DELAY_S - elapsed, 0.0)
            room = was_go and self._line_reachable(v + a * dt, dist - v * dt)  # still room next tick
            margin = GAP_WITHDRAW_MARGIN_S if room else GAP_MARGIN_S
            fits = all(
                c[0]
                - c[4] / 2 / max(c[2], 0.1)
                - delay
                - (np.sqrt(v**2 + 2 * a * (c[3] + self.params.length + 2.0)) - v) / a
                >= margin
                for c in cars
            )  # fmt: skip  (no crossing car in range: an empty junction is an acceptable gap)
            if fits and not blocked:
                self._go, self._go_until = True, nose + reach
                self._go_t = ego.t if not was_go else self._go_t
        return replace(action, alpha_v=max(action.alpha_v, 1.0), brake=0.0) if self._go else action

    def _junction_stop(
        self, ego, feats: FeatureFrame, action: PolicyAction, stop_s: float | None
    ) -> float | None:
        """Stop line (bumper s) JUNCTION_STOP_M before the junction entry while the cross traffic is not clear (the
        expert's commit/abort hysteresis on intersection_gap) or the policy asks for a near stop (alpha_v < _YIELD_ALPHA: it
        would otherwise creep the nose into the cross lane), and the ego can still stop there; else `stop_s` as is."""
        gap = feats.raw[I_INTERSECTION_GAP]
        d = max(
            feats.dist_to_junction - JUNCTION_STOP_M, 0.1
        )  # past the line: stop where it is (a line at or behind s0 is ignored)
        yielding = not self._go and (gap < (1.0 if ego.vx < 0.3 else 0.0) or action.alpha_v < _YIELD_ALPHA)
        if yielding and (
            ego.vx < HOLD_SPEED or ego.vx**2 / (2 * JUNCTION_STOP_DECEL) < d
        ):  # a creep past the line is held too
            line = (
                feats.route_s + self.params.a + BUMPER_EXTRA + d + self.ref_cfg.stop_buffer
            )  # the reference stops stop_buffer short
            return line if stop_s is None else min(stop_s, line)
        return stop_s

    def _lag_compensated(self, u: Control) -> Control:
        """steer_tau > 0: the MPC plans the wheel angle the car should have next tick; the actuator is first-order, so
        command the angle that gets it there from the modelled realised angle (shortcut: open loop, the fallback and
        stop paths bypass it; upgrade by feeding the measured angle where a sim provides it)."""
        c = self.mpc_cfg
        a = 1.0 - np.exp(-c.dt / c.steer_tau)
        cmd = float(np.clip(self._d_real + (u.delta - self._d_real) / a, -c.delta_max, c.delta_max))
        step = np.clip(a * (cmd - self._d_real), -c.ddelta_max, c.ddelta_max)
        self._d_real += float(step)
        return replace(u, delta=cmd)

    def _finish(self, ego, action, feats, res, ref, traj=None) -> StackOutput:
        u = self._lag_compensated(res.control) if self.mpc_cfg.steer_tau > 0 else res.control
        command = (
            self._accel_fb.command(u, ego.vx, self.params, self.lm)
            if self._accel_fb
            else control_to_actuator(u, ego.vx, self.params, self.lm)
        )
        if (
            action.brake >= 0.5 and ego.vx < HOLD_SPEED
        ):  # stop request at standstill: the MPC would creep (R-30)
            command = ActuatorCommand(command.steer, 0.0, max(command.brake, HOLD_BRAKE))
        self.last_control = res.control
        self.extractor.lateral_target = action.delta_y
        return StackOutput(command, res.control, action, feats, res, ref, traj)

    # -- frenet mode ---------------------------------------------------------------------------------------------

    def _act_frenet(self, obs: Observation, action: PolicyAction, feats: FeatureFrame) -> StackOutput:
        ego = obs.ego
        action = self._overtaking(action, feats)
        # every tick, so the stamp solve assumes (ego.t) is exact
        preds = (
            _cv_predictions(obs.objects, ego)
            if self.tracker is None
            else tuple(predict_objects(self.tracker.track_details(), self._graph, self.pred_cfg))
        )
        if self._k % self.plan_every == 0 or self.traj is None:  # planner at 10 Hz, MPC at 20 Hz
            self.traj = self._plan(obs, action, feats, preds)
        self._k += 1
        return self._follow(obs, action, feats, self.traj, preds)

    def _follow(
        self, obs: Observation, action: PolicyAction, feats: FeatureFrame, traj, preds
    ) -> StackOutput:
        """Reference, corridor and rows from a LocalTrajectory (the stack's own, or an external planner's)."""
        ego, c = obs.ego, self.mpc_cfg
        t_nodes = (
            ego.t + (np.arange(c.N + 1) + 1) * c.dt
        )  # node 0 is the delay-compensated state, as in solve
        ref, _ = reference_from_trajectory(
            traj, t_nodes
        )  # shortcut: stale/short flag unused, the fallback chain is X6
        corridor = corridor_from_trajectory(traj, t_nodes) if c.use_corridor else None
        if traj.status == "ok":
            off = (
                ego.t + c.dt - traj.t0
            )  # spec windows count from the plan's t0, the controller's from t_nodes[0]
            specs = tuple(replace(sp, t_from=sp.t_from - off, t_to=sp.t_to - off) for sp in traj.specs)
            obstacles = ()  # the plan's decisions; () means "no conflicts"
        else:  # stop_trajectory carries specs=() whatever is around: decide from the reference, as route mode does
            specs, obstacles = None, self._obstacles(obs, feats.route_s, 0.0)
        res = self._solve(
            ego, ref, feats.mu_est, obstacles=obstacles, brake_request=bool(action.brake >= 0.5),
            corridor=corridor, predictions=preds, specs=specs,
        )  # fmt: skip
        return self._finish(ego, action, feats, res, ref, traj)

    def _overtaking(self, action: PolicyAction, feats: FeatureFrame) -> PolicyAction:
        """The policy sees the stopped car as a lead in its own lane and answers with alpha_v -> 0 and the brake flag;
        while the behaviour layer overtakes that very car both would stall the ego half-way into the other lane. Any
        other lead (a pedestrian, a braking car) keeps the policy's say; the rest of a cone row counts as that car."""
        b = self.behavior
        if (
            b.state == "OVERTAKE"
            and feats.lead is not None
            and feats.lead.id in b._d.get("row", {b._d["ob"].id})
        ):
            return replace(action, alpha_v=1.0, brake=0.0)
        return action

    def _plan_start(self, ego):
        """Plan from where the previous trajectory says the ego is now, not from the measured state: the MPC lags the
        plan and replanning from the lagged state makes the pair weave (observed: 1.5 m, 3 s period). Falls back to
        the measured state when there is no usable previous plan or the ego is more than _RESET_M / _RESET_V off it.
        shortcut: fixed thresholds, no recovery blending; revisit if the reset fires in the benchmarks."""
        prev = self.traj
        if prev is None or prev.status != "ok" or not 0.0 <= ego.t - prev.t0 <= 0.5 or ego.vx < HOLD_SPEED:
            return (
                ego  # below HOLD_SPEED a reference ahead of the ego makes the MPC creep and lock the steering
            )
        tq = ego.t - prev.t0
        ip = lambda f: float(np.interp(tq, prev.t, f))
        x, y, psi, v = ip(prev.x), ip(prev.y), float(np.interp(tq, prev.t, np.unwrap(prev.psi))), ip(prev.v)
        if np.hypot(x - ego.x, y - ego.y) > _RESET_M or abs(v - ego.vx) > _RESET_V:
            return ego
        return replace(ego, x=x, y=y, psi=psi, vx=v, vy=0.0, r=v * ip(prev.kappa), ax=ip(prev.a))

    def _pull_stop_point(self, m: Maneuver, rb: Route, ego, elapsed: float, mu: float) -> Maneuver:
        """Stop point of a pull-over. The road a lane change needs, req(v): the larger of the curvature-limited S-curve
        (sqrt(5.77 D / kappa_max)) and the lane-change time at the lateral grip left beside braking at the MRM
        deceleration, times the speed, plus PULL_MARGIN_M. During the 3 s wait brake at most wait_decel (never
        accelerate; s_stop None when coasting) so that req still fits at its end; afterwards the stop point is at least
        req ahead (the behaviour's own v^2/(2a) leaves the lattice no slack to steer). Once on the shoulder the
        supervisor switches to the in-lane stop."""
        d = abs(self._routes[self.shoulder_lane].project(ego.x, ego.y).lateral)
        b, g = self.behavior.cfg, 9.81
        a_after = min(b.mrm_decel, b.mrm_mu_frac * mu * g)
        mug = self.lattice_cfg.fric_margin * mu * g
        t_lc = np.sqrt(5.77 * d / max(np.sqrt(max(mug**2 - a_after**2, 0.0)), 0.3 * mug))
        l_kappa = np.sqrt(5.77 * d / self.lattice_cfg.kappa_max)
        req = lambda v: max(l_kappa, v * t_lc) + PULL_MARGIN_M
        s, v = rb.project(ego.x, ego.y).s, ego.vx
        if elapsed >= PULL_DELAY_S:
            return replace(m, v_target=min(m.v_target, v), s_stop=s + max(v**2 / (2 * a_after), req(v)))
        a = wait_decel(v, PULL_DELAY_S - elapsed, a_after, req, self.ref_cfg.a_lon_comfort)
        return replace(m, v_target=min(m.v_target, v), s_stop=s + v**2 / (2 * a) if a > 1e-3 else None)

    def _curve_cap(self, route: Route, obs: Observation, mu: float) -> float:
        """Speed now from which the comfort lateral acceleration holds on the curves ahead at comfort deceleration: the
        route-mode reference's rule 1 (same a_lat_max, same mu), so both modes slow for curves alike."""
        c, v = self.ref_cfg, obs.ego.vx
        a_lat = min(c.a_lat_max, self.mpc_cfg.friction_margin * max(mu, 0.0) * 9.81)
        g = np.arange(0.0, v**2 / (2 * c.a_lon_comfort) + 11.0, 1.0)
        s0 = route.project(obs.ego.x, obs.ego.y).s
        kappa = np.maximum(np.abs(route.sample(s0 + g)["kappa"]), 1e-4)
        return float(np.sqrt(np.min(a_lat / kappa + 2 * c.a_lon_comfort * g)))

    def _plan(self, obs, action, feats, preds) -> LocalTrajectory:
        ego, tr = obs.ego, obs.context
        rb = self._routes[self._frame]
        goal = (float(rb.x[-1]), float(rb.y[-1]))
        lane = self._graph.nearest_segment(ego.x, ego.y, ego.psi) if self._graph else 0
        odd = OddStatus(True, (), feats.mu_est, 0.0)
        plan = lambda r, i: LanePlan((i,), r, ("follow",), goal, ())
        cm = self._costmap(obs) if self._grid is not None else None
        world = WorldModel(ego, plan(rb, self._frame), lane, (), preds, cm, tr, feats.mu_est, odd)
        # R157 5.2.6.5.2.3: no lane change in the first 3 s of the MRM. The lane is kept, braking gently enough that
        # the road left at the end of the wait still holds the lane change (wait_decel). A hazard drops the pull-over
        # (the supervisor switches to in_lane_stop), which is the "unless needed" case.
        late = self._pull_over and ego.t - self._pull_t0 >= PULL_DELAY_S
        kw = (
            {"supervisor": "mrm", "shoulder": self.shoulder_lane if late else None} if self._pull_over else {}
        )
        m = self.behavior.step(world, ego.t, **kw)
        if self._pull_over:
            m = self._pull_stop_point(m, rb, ego, ego.t - self._pull_t0, feats.mu_est)
        action = self._overtaking(action, feats)
        rt = self._routes[m.target_lane]
        s_stop = m.s_stop
        if (
            s_stop is not None
        ):  # behaviour s is in the frame it saw; the lattice plans in the target lane's frame
            if rt is not rb:
                p = rb.sample(np.array([s_stop]))
                s_stop = rt.project(float(p["x"][0]), float(p["y"][0])).s
            s_stop = max(s_stop - self.ref_cfg.stop_buffer, rt.project(ego.x, ego.y).s)
        v_target = min(m.v_target * action.alpha_v, self._curve_cap(rt, obs, feats.mu_est))
        if s_stop is not None:
            ac, d = self.ref_cfg.a_lon_comfort, s_stop - rt.project(ego.x, ego.y).s
            # the speed that still stops at comfort deceleration (the route-mode reference does the same). A limit-speed
            # target and a far stop point put a constant of 100+ into every candidate's cost, which turns the lattice's
            # 10 % hysteresis into a lateral dodge: hand the point over only inside braking distance + _STOP_LEAD_M
            v_target = min(v_target, float(np.sqrt(2 * ac * d)))
            s_stop = s_stop if d <= ego.vx**2 / (2 * ac) + _STOP_LEAD_M else None
        m = replace(m, v_target=v_target, s_stop=s_stop)
        self._frame = m.target_lane
        ego = self._plan_start(ego)
        world = replace(world, ego=ego, plan=plan(rt, m.target_lane))
        if action.brake >= 0.5:
            return self.lattice.stop_trajectory(world, ego.t)
        half = rt.lane_width[0] / 2 - self.lattice_cfg.corridor_margin
        return self.lattice.plan(world, m, ego.t, d_pref=float(np.clip(action.delta_y, -half, half)))

    def _costmap(self, obs: Observation):
        """Scan -> voxel grid -> costmap (odom = LiteSim world). shortcut: the scan is lidar2d over ground-truth boxes,
        the LiteSim stand-in for the sensor, planar, so no ground segmentation (ground_z NaN = ego plane at z 0); no lane
        layer, no radar (the stack has no radar input). Points inside the tracker's confirmed boxes (inflated) carve
        free space but add no hit, so a passing car leaves no ghost trail (F26). CARLA gets /map/costmap from mapping_node (A19)."""
        ego, g, m = obs.ego, self._grid, self.map_cfg
        pts, _ = lidar2d(ego, obs.objects)
        c, s = np.cos(ego.psi), np.sin(ego.psi)
        world = np.column_stack(
            [
                ego.x + c * pts[:, 0] - s * pts[:, 1],
                ego.y + s * pts[:, 0] + c * pts[:, 1],
                pts[:, 2] + _MOUNT_Z,
            ]
        )
        g.scroll((ego.x, ego.y, 0.0))
        dyn = None
        if self.tracker is not None:
            dyn = ~points_in_boxes(world, [d.obj for d in self.tracker.track_details()])
        g.update(world, (ego.x, ego.y, _MOUNT_Z), dyn)
        nx, ny, _ = g._n
        return build_costmap(
            g, np.full((nx, ny), np.nan), None, np.zeros((nx, ny), bool), h_lo=m.h_lo, h_hi=m.h_hi,
            r_inscribed=m.r_inscribed, r_inflate=m.r_inflate, k=m.k, stamp=ego.t,
        )  # fmt: skip

    def _crossing_cars(self, obs: Observation, route_s: float) -> list[tuple[ObjectState, float, bool, bool]]:
        """Vehicles driving across the route, as (car, route s of its lane's near edge, conflict, stoppable). Conflict: the
        car's constant-velocity occupancy of the ego's lane overlaps, in time, the ego's occupancy of that lane. Stoppable:
        the ego can still stop its nose short of the lane (CROSS_STOP_DECEL, lag). Stop short or clear: a stoppable
        conflict is yielded to (stop line), anything else is not braked for - stopping with the nose in the lane is worse."""
        r, ego, p = self.route, obs.ego, self.params
        i0, i1 = np.searchsorted(r.s, [route_s - 5.0, route_s + _CORRIDOR_AHEAD + 5.0])
        w = slice(max(i0 - 1, 0), i1 + 1)
        wx, wy, wpsi, ws = r.x[w], r.y[w], r.psi[w], r.s[w]
        nose, v, out = route_s + p.a + BUMPER_EXTRA, max(ego.vx, 0.0), []
        a = CROSS_LAUNCH_A
        for o in obs.objects:
            if o.cls not in (ObjectClass.CAR, ObjectClass.TRUCK, ObjectClass.CYCLIST) or np.hypot(o.vx, o.vy) < MOVING:
                continue
            px, py = o.x + o.vx * _CROSS_T, o.y + o.vy * _CROSS_T
            j = np.argmin((px[:, None] - wx) ** 2 + (py[:, None] - wy) ** 2, axis=1)
            lat = -(px - wx[j]) * np.sin(wpsi[j]) + (py - wy[j]) * np.cos(wpsi[j])
            ang = abs(wrap_angle(_heading(o) - wpsi[j[0]]))
            inside = (np.abs(lat) <= p.width / 2 + o.length / 2) & (ws[j] >= route_s) & (ws[j] <= route_s + _CORRIDOR_AHEAD)
            if not SAME_DIR < ang < np.pi - SAME_DIR or not inside.any():
                continue  # same-direction and oncoming traffic is the lead / obstacle logic's
            k = np.flatnonzero(inside)
            t_in, t_out, s_c = _CROSS_T[k[0]], _CROSS_T[k[-1]], float(ws[j[k[0]]])
            z0, z1 = s_c - o.width / 2, s_c + o.width / 2  # the car's lane along the route
            when = lambda d: 0.0 if d <= 0 else (np.sqrt(v * v + 2 * a * d) - v) / a  # ego reaches `d` m ahead
            conflict = when(z0 - nose) - CROSS_MARGIN_S < t_out and when(z1 - nose + p.length) + CROSS_MARGIN_S > t_in
            stoppable = z0 - nose > 0 and v * CROSS_STOP_LAG_S + v * v / (2 * CROSS_STOP_DECEL) <= z0 - CROSS_STOP_M - nose + 0.5
            out.append((o, z0, bool(conflict), bool(stoppable)))
        return out

    def _obstacles(self, obs: Observation, route_s: float, delta_y: float) -> list[ObjectState]:
        """Objects whose constant-velocity path enters the ego corridor within the horizon, nearest first. A crossing car the
        ego can no longer stop short of is left out (the ego clears the lane; braking inside it gets the ego hit)."""
        skip = {c[0].id for c in self._crossing_cars(obs, route_s) if not c[3]}
        r, c, ego = self.route, self.mpc_cfg, obs.ego
        i0, i1 = np.searchsorted(r.s, [route_s - 5.0, route_s + _CORRIDOR_AHEAD + 5.0])
        w = slice(max(i0 - 1, 0), i1 + 1)
        wx, wy, wpsi, ws = r.x[w], r.y[w], r.psi[w], r.s[w]
        t = np.arange(c.N + 1) * c.dt
        half = self.params.width / 2 + _CORRIDOR_MARGIN
        hits = []
        for o in obs.objects:
            if o.id in skip:
                continue
            px, py = o.x + o.vx * t, o.y + o.vy * t
            j = np.argmin((px[:, None] - wx) ** 2 + (py[:, None] - wy) ** 2, axis=1)
            lat = -(px - wx[j]) * np.sin(wpsi[j]) + (py - wy[j]) * np.cos(wpsi[j])
            inside = (
                (np.abs(lat - delta_y) <= half) & (ws[j] >= route_s) & (ws[j] <= route_s + _CORRIDOR_AHEAD)
            )
            if inside.any():
                hits.append((np.hypot(o.x - ego.x, o.y - ego.y), o))
        hits.sort(key=lambda h: h[0])
        return [o for _, o in hits[: c.max_obstacles]]
