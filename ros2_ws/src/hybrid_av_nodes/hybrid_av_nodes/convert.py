"""Message <-> library dataclass conversions (interfaces.md section 14).

Pure core: no rclpy and no message imports. Functions read anything with the same attributes as the ROS
message; "fill" functions write into a message passed in. float32 message fields are rounded to float32
on write, which is what a real message stores, so the Mac tests (SimpleNamespace trees) see the same values.
"""

import array
import copy
import math
from collections.abc import Callable, Sequence
from types import SimpleNamespace as NS
from typing import Any

import numpy as np

from hybrid_av.features.extractor import FeatureFrame
from hybrid_av.features.spec import I_HEADING_ERROR, I_LATERAL_OFFSET, I_STOP_DIST
from hybrid_av.geometry import unwrap_near
from hybrid_av.mpc.controller import MPCResult, Reference
from hybrid_av.perception.base import Box3D, RadarDetection
from hybrid_av.planning.route import Route, RouteBuilder
from hybrid_av.types import (
    ActuatorCommand,
    ConstraintSpec,
    EgoState,
    Hypothesis,
    LanePlan,
    LocalTrajectory,
    Maneuver,
    ObjectClass,
    ObjectState,
    Observation,
    PolicyAction,
    PredictedObject,
    TrackDetail,
    TrafficContext,
    TrafficLightState,
)

# float32 fields per message type (interfaces.md section 14)
F32_FIELDS: dict[str, tuple[str, ...]] = {
    "FeatureVector": ("raw", "normalized", "mu_est", "route_s"),
    "PolicyAction": ("alpha_v", "delta_y", "brake"),
    "ReferenceTrajectory": ("dt", "x", "y", "psi", "v"),
    "MpcDiagnostics": ("solve_time_ms", "cost", "slack_friction_max", "slack_obstacle_max", "delta", "ax"),
    "VehicleCommand": ("steer", "throttle", "brake"),
    "TrafficContext": (
        "dist_to_stop_line",
        "dist_to_stop_sign",
        "dist_to_junction",
        "speed_limit",
        "lane_width",
        "road_grade",
        "surface_roughness",
    ),
    "Track": ("yaw", "pos_cov", "yaw_rate", "accel", "model_probs", "cov", "score"),
    "RouteInfo": ("x", "y", "speed_limit", "lane_width"),
}

_POINT_FLOAT32 = 7  # sensor_msgs/PointField.FLOAT32
_POINT_DTYPES = {1: "i1", 2: "u1", 3: "<i2", 4: "<u2", 5: "<i4", 6: "<u4", 7: "<f4", 8: "<f8"}


def _f32(v: float) -> float:
    return float(np.float32(v))


def _f32s(a) -> list[float]:
    # a plain list: rclpy's float32[] setters reject float32 ndarrays
    return np.asarray(a, dtype=np.float32).tolist()


# --- time and orientation --------------------------------------------------
def stamp_to_sec(stamp) -> float:
    return stamp.sec + stamp.nanosec / 1e9


def fill_stamp(stamp, t: float) -> None:
    sec = math.floor(t)
    nanosec = round((t - sec) * 1e9)
    if nanosec >= 1_000_000_000:
        sec, nanosec = sec + 1, nanosec - 1_000_000_000
    stamp.sec, stamp.nanosec = sec, nanosec


def yaw_from_quat(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def fill_quat_from_yaw(q, yaw: float) -> None:
    q.x = q.y = 0.0
    q.z, q.w = math.sin(yaw / 2.0), math.cos(yaw / 2.0)


class HeadingUnwrapper:
    """Continuous heading across +-pi. `prev` seeds the first value (default: the first yaw is returned as is)."""

    def __init__(self, prev: float | None = None) -> None:
        self.prev = prev

    def __call__(self, yaw: float) -> float:
        self.prev = yaw if self.prev is None else unwrap_near(yaw, self.prev)
        return self.prev


# --- ego ---------------------------------------------------------------------
def ego_from_odometry(msg, unwrap: HeadingUnwrapper) -> EgoState:
    p, tw = msg.pose.pose, msg.twist.twist
    return EgoState(
        t=stamp_to_sec(msg.header.stamp),
        x=p.position.x,
        y=p.position.y,
        psi=unwrap(yaw_from_quat(p.orientation)),
        vx=tw.linear.x,
        vy=tw.linear.y,
        r=tw.angular.z,
    )


def fill_odometry(msg, ego: EgoState, frame_id: str, child_frame_id: str) -> None:
    msg.header.frame_id, msg.child_frame_id = frame_id, child_frame_id
    p, tw = msg.pose.pose, msg.twist.twist
    p.position.x, p.position.y, p.position.z = ego.x, ego.y, 0.0
    fill_quat_from_yaw(p.orientation, ego.psi)
    tw.linear.x, tw.linear.y, tw.angular.z = ego.vx, ego.vy, ego.r


# --- objects -----------------------------------------------------------------
def objects_from_track_array(msg) -> tuple[ObjectState, ...]:
    out = []
    for t in msg.tracks:
        cov = np.asarray(t.pos_cov, dtype=np.float64).reshape(2, 2)
        out.append(
            ObjectState(
                id=int(t.id), cls=ObjectClass(t.cls),
                x=t.position.x, y=t.position.y, z=t.position.z, yaw=t.yaw,
                length=t.size.x, width=t.size.y, height=t.size.z,
                vx=t.velocity.x, vy=t.velocity.y,
                pos_cov=cov if cov.any() else None,  # all zeros = ground truth
            )
        )  # fmt: skip
    return tuple(out)


def fill_track_array(msg, objects: Sequence[ObjectState], track_factory: Callable[[], Any]) -> None:
    tracks = []
    for o in objects:
        t = track_factory()
        t.id, t.cls = o.id, int(o.cls)
        t.position.x, t.position.y, t.position.z = o.x, o.y, o.z
        t.yaw = _f32(o.yaw)
        t.size.x, t.size.y, t.size.z = o.length, o.width, o.height
        t.velocity.x, t.velocity.y, t.velocity.z = o.vx, o.vy, 0.0
        t.pos_cov = _f32s(np.zeros(4) if o.pos_cov is None else np.asarray(o.pos_cov).reshape(4))
        tracks.append(t)
    msg.tracks = tracks


def fill_track_details(msg, details: Sequence[TrackDetail], track_factory: Callable[[], Any]) -> None:
    fill_track_array(msg, [d.obj for d in details], track_factory)
    for t, d in zip(msg.tracks, details):
        t.yaw_rate, t.accel = _f32(d.x[5]), _f32(d.x[6])
        t.model_probs, t.cov = _f32s(d.mu), _f32s(np.asarray(d.P).reshape(49))
        t.score, t.coasting = _f32(d.score), bool(d.coasting)


def details_from_track_array(msg) -> list[TrackDetail]:
    out = []
    for o, t in zip(objects_from_track_array(msg), msg.tracks):
        x = np.array([o.x, o.y, o.z, math.hypot(o.vx, o.vy), o.yaw, t.yaw_rate, t.accel])
        P = np.asarray(t.cov, dtype=np.float64).reshape(7, 7)
        out.append(
            TrackDetail(o, x, P, np.asarray(t.model_probs, dtype=np.float64), t.score, bool(t.coasting))
        )
    return out


def track_markers(msg, marker_factory: Callable[[], Any]) -> list:
    """DELETEALL, then per track a CUBE, an ARROW (1 s of travel) and a TEXT_VIEW_FACING label."""
    clear = marker_factory()
    clear.action = 3
    out = [clear]
    for t in msg.tracks:
        for ns, kind in (("box", 1), ("arrow", 0), ("text", 9)):
            k = marker_factory()
            k.header.stamp, k.header.frame_id = copy.copy(msg.header.stamp), msg.header.frame_id
            k.ns, k.id, k.type, k.action = ns, int(t.id), kind, 0
            p, v = t.position, t.velocity
            k.pose.position.x, k.pose.position.y, k.pose.position.z = p.x, p.y, p.z
            if ns == "box":
                fill_quat_from_yaw(k.pose.orientation, t.yaw)
                k.scale.x, k.scale.y, k.scale.z = t.size.x, t.size.y, t.size.z
                k.color.r, k.color.g, k.color.b, k.color.a = 0.2, 0.8, 0.2, 0.4
            elif ns == "arrow":
                Pt = type(k.pose.position)  # Point, or the test namespace
                k.points = [Pt(x=p.x, y=p.y, z=p.z), Pt(x=p.x + v.x, y=p.y + v.y, z=p.z)]
                k.scale.x, k.scale.y, k.scale.z = 0.15, 0.3, 0.0
                k.color.r, k.color.g, k.color.b, k.color.a = 1.0, 0.8, 0.0, 1.0
            else:
                k.pose.position.z = p.z + t.size.z / 2 + 0.5
                k.text = f"{int(t.id)}: {math.hypot(v.x, v.y):.1f} m/s"
                k.scale.z = 0.6
                k.color.r = k.color.g = k.color.b = k.color.a = 1.0
            out.append(k)
    return out


# --- predictions, occupancy grids, voxels ----------------------------------------------
def fill_predictions(msg, preds: Sequence[PredictedObject], factory: Callable[[], Any]) -> None:
    objs = []
    for p in preds:
        o = factory()
        o.track_id, o.cls = int(p.track_id), int(p.cls)
        o.size.x, o.size.y, o.size.z = (_f32(v) for v in p.size)
        h = p.hypotheses
        o.prob = _f32s([k.prob for k in h])
        for f in ("x", "y", "psi", "radius"):
            setattr(o, f, _f32s(np.concatenate([getattr(k, f) for k in h])))
        objs.append(o)
    msg.objects = objs


def predictions_from_msg(msg) -> list[PredictedObject]:
    out = []
    for o in msg.objects:
        n = len(o.prob)
        a = {f: np.asarray(getattr(o, f), np.float64).reshape(n, -1) for f in ("x", "y", "psi", "radius")}
        hyps = tuple(
            Hypothesis(float(o.prob[i]), *(a[f][i] for f in ("x", "y", "psi", "radius"))) for i in range(n)
        )
        out.append(PredictedObject(int(o.track_id), ObjectClass(o.cls), (o.size.x, o.size.y, o.size.z), hyps))
    return out


def prediction_markers(msg, marker_factory: Callable[[], Any]) -> list:
    """DELETEALL, then one LINE_STRIP per hypothesis, width 0.05 + 0.25 * probability."""
    clear = marker_factory()
    clear.action = 3
    out = [clear]
    for o in msg.objects:
        n = len(o.prob)
        for i in range(n):
            k = marker_factory()
            k.header.stamp, k.header.frame_id = copy.copy(msg.header.stamp), msg.header.frame_id
            k.ns, k.id, k.type, k.action = "pred", int(o.track_id) * 8 + i, 4, 0
            Pt = type(k.pose.position)
            sl = slice(i * len(o.x) // n, (i + 1) * len(o.x) // n)
            k.points = [Pt(x=x, y=y, z=0.1) for x, y in zip(o.x[sl], o.y[sl])]
            k.scale.x = 0.05 + 0.25 * float(o.prob[i])
            k.color.r, k.color.g, k.color.b, k.color.a = 1.0, 0.3, 0.1, 0.8
            out.append(k)
    return out


def occupancy_data(cost: np.ndarray, z_min: np.ndarray) -> np.ndarray:
    """Costmap 0..254 -> OccupancyGrid int8 0..100; columns without a z estimate (unknown) -> -1."""
    out = np.rint(np.asarray(cost, np.float64) * 100.0 / 254.0).astype(np.int8)
    out[np.isnan(z_min)] = -1
    return out


def fill_occupancy_grid(msg, data: np.ndarray, res: float, origin_xy, frame_id: str) -> None:
    """data (H, W) int8, row = y cell, column = x cell; origin_xy the corner of cell (0, 0)."""
    msg.header.frame_id = frame_id
    msg.info.resolution = _f32(res)
    msg.info.height, msg.info.width = data.shape
    msg.info.origin.position.x, msg.info.origin.position.y = float(origin_xy[0]), float(origin_xy[1])
    msg.info.origin.orientation.w = 1.0
    msg.data = array.array("b", np.ascontiguousarray(data, np.int8).tobytes())


def fill_voxel_cloud(msg, xyz: np.ndarray, field_factory: Callable[[], Any]) -> None:
    fill_pointcloud2(msg, xyz, ("x", "y", "z"), field_factory)


def context_from_msg(msg) -> TrafficContext:
    return TrafficContext(
        TrafficLightState(msg.light_state), msg.dist_to_stop_line, msg.dist_to_stop_sign,
        msg.dist_to_junction, msg.speed_limit, msg.lane_width, msg.road_grade, msg.surface_roughness,
    )  # fmt: skip


def fill_context(msg, ctx: TrafficContext) -> None:
    msg.light_state = int(ctx.light_state)
    for f in F32_FIELDS["TrafficContext"]:
        setattr(msg, f, _f32(getattr(ctx, f)))


# --- route -------------------------------------------------------------------
def route_from_msg(msg) -> Route:
    xy = np.column_stack([np.asarray(msg.x, np.float64), np.asarray(msg.y, np.float64)])
    return RouteBuilder.from_waypoints(
        xy, np.asarray(msg.speed_limit, np.float64), np.asarray(msg.lane_width, np.float64), spacing=0.5
    )


def fill_route(msg, route: Route) -> None:
    msg.x, msg.y = _f32s(route.x), _f32s(route.y)
    msg.speed_limit, msg.lane_width = _f32s(route.speed_limit), _f32s(route.lane_width)


# --- policy action, command, features, diagnostics, reference ---------------------
def action_from_msg(msg) -> PolicyAction:
    return PolicyAction(msg.alpha_v, msg.delta_y, msg.brake)


def fill_action(msg, a: PolicyAction, policy_hash: str) -> None:
    msg.alpha_v, msg.delta_y, msg.brake = _f32(a.alpha_v), _f32(a.delta_y), _f32(a.brake)
    msg.policy_hash = policy_hash


def command_from_msg(msg) -> ActuatorCommand:
    return ActuatorCommand(msg.steer, msg.throttle, msg.brake)


def fill_command(msg, cmd: ActuatorCommand) -> None:
    msg.steer, msg.throttle, msg.brake = _f32(cmd.steer), _f32(cmd.throttle), _f32(cmd.brake)


def fill_features(msg, frame, source: str) -> None:
    msg.raw, msg.normalized = _f32s(frame.raw), _f32s(frame.z)
    msg.mu_est, msg.route_s, msg.source = _f32(frame.mu_est), _f32(frame.route_s), source


def frame_from_feature_msg(msg) -> FeatureFrame:
    """dist_to_junction is not on the wire: slot 23 (min stop distance, capped at 100 m) stands in for it."""
    raw = np.asarray(msg.raw, dtype=np.float64)
    stop = raw[I_STOP_DIST]
    return FeatureFrame(
        raw, np.asarray(msg.normalized, dtype=np.float32), msg.route_s, raw[I_LATERAL_OFFSET],
        raw[I_HEADING_ERROR], msg.mu_est, None, None, stop if stop < 100.0 else math.inf, math.inf,
    )  # fmt: skip


def fill_diagnostics(msg, res: MPCResult) -> None:
    msg.status = res.status
    msg.solve_time_ms = _f32(res.solve_time * 1e3)
    msg.cost = _f32(res.cost)
    msg.slack_friction_max, msg.slack_obstacle_max = (
        _f32(res.slack_friction_max),
        _f32(res.slack_obstacle_max),
    )
    msg.delta, msg.ax = _f32(res.control.delta), _f32(res.control.ax)


def fill_reference(msg, ref: Reference, dt: float) -> None:
    msg.dt = _f32(dt)
    msg.x, msg.y, msg.psi, msg.v = _f32s(ref.x), _f32s(ref.y), _f32s(ref.psi), _f32s(ref.v)


# --- PointCloud2 ---------------------------------------------------------------
def _cloud(msg) -> np.ndarray:
    dt = np.dtype(
        {
            "names": [f.name for f in msg.fields],
            "formats": [_POINT_DTYPES[f.datatype] for f in msg.fields],
            "offsets": [f.offset for f in msg.fields],
            "itemsize": msg.point_step,
        }
    )
    return np.frombuffer(msg.data, dtype=dt, count=msg.width * msg.height)


def xyzi_from_pointcloud2(msg) -> np.ndarray:
    c = _cloud(msg)
    return np.column_stack([c["x"], c["y"], c["z"], c["intensity"]]).astype(np.float32, copy=False)


def xyz_from_pointcloud2(msg) -> np.ndarray:
    c = _cloud(msg)
    return np.column_stack([c["x"], c["y"], c["z"]]).astype(np.float64)


def radar_from_pointcloud2(msg, sensor_id: str) -> list[RadarDetection]:
    c = _cloud(msg)
    cols = [c[k].astype(np.float64).tolist() for k in ("depth", "azimuth", "altitude", "velocity")]
    return [RadarDetection(d, az, al, v, sensor_id) for d, az, al, v in zip(*cols)]


def fill_pointcloud2(
    msg, arr: np.ndarray, field_names: Sequence[str], field_factory: Callable[[], Any]
) -> None:
    arr = np.ascontiguousarray(arr, dtype="<f4")
    fields = []
    for i, name in enumerate(field_names):
        f = field_factory()
        f.name, f.offset, f.datatype, f.count = name, 4 * i, _POINT_FLOAT32, 1
        fields.append(f)
    msg.fields = fields
    msg.height, msg.width, msg.is_bigendian, msg.is_dense = 1, len(arr), False, True
    msg.point_step = 4 * len(field_names)
    msg.row_step = msg.point_step * len(arr)
    msg.data = array.array("B", arr.tobytes())  # rclpy uint8[] setter: fast only for array.array


def fill_pointcloud2_structured(msg, rec: np.ndarray, field_factory: Callable[[], Any]) -> None:
    dt = rec.dtype
    fields = []
    for name in dt.names:
        f = field_factory()
        f.name, f.offset, f.count = name, dt.fields[name][1], 1
        f.datatype = next(k for k, v in _POINT_DTYPES.items() if np.dtype(v) == dt.fields[name][0])
        fields.append(f)
    msg.fields = fields
    msg.height, msg.width, msg.is_bigendian, msg.is_dense = 1, len(rec), False, True
    msg.point_step = dt.itemsize
    msg.row_step = msg.point_step * len(rec)
    msg.data = array.array("B", np.ascontiguousarray(rec).tobytes())


# --- 3D detections -----------------------------------------------------------------
def boxes_from_detection_array(msg) -> list[Box3D]:
    out = []
    for d in msg.detections:
        c, s, h = d.bbox.center, d.bbox.size, d.results[0].hypothesis
        out.append(
            Box3D(c.position.x, c.position.y, c.position.z, s.x, s.y, s.z, yaw_from_quat(c.orientation),
                  ObjectClass[h.class_id], h.score)
        )  # fmt: skip
    return out


VOTE_IDS = ("vote_vehicle", "vote_person", "vote_thermal")  # class_id of results[1..3]


def votes_from_detection_array(msg) -> list[np.ndarray] | None:
    """One (3,) float32 array per detection from results[1..3]; None when any detection carries no votes."""
    out = []
    for d in msg.detections:
        r = {x.hypothesis.class_id: x.hypothesis.score for x in d.results[1:]}
        if not all(k in r for k in VOTE_IDS):
            return None
        out.append(np.array([r[k] for k in VOTE_IDS], np.float32))
    return out


def fill_detection_array(
    msg,
    boxes: Sequence[Box3D],
    det_factory: Callable[[], Any],
    votes: Sequence[np.ndarray] | None = None,
) -> None:
    """`det_factory()` returns a detection whose `results` already holds one hypothesis; votes go to results[1..3]."""
    dets = []
    for b in boxes:
        d = det_factory()
        c = d.bbox.center
        c.position.x, c.position.y, c.position.z = b.x, b.y, b.z
        fill_quat_from_yaw(c.orientation, b.yaw)
        d.bbox.size.x, d.bbox.size.y, d.bbox.size.z = b.length, b.width, b.height
        d.results[0].hypothesis.class_id = b.cls.name
        d.results[0].hypothesis.score = _f32(b.score)
        if votes is not None:
            d.results = [d.results[0]] + [copy.deepcopy(d.results[0]) for _ in VOTE_IDS]
            for r, k, v in zip(d.results[1:], VOTE_IDS, votes[len(dets)], strict=True):
                r.hypothesis.class_id, r.hypothesis.score = k, _f32(v)
        dets.append(d)
    msg.detections = dets


# --- planning messages -------------------------------------------------------------
SPEC_KINDS = ("yield", "keep_left", "keep_right")  # ConstraintSpec.kind code = index


def fill_local_trajectory(msg, traj: LocalTrajectory, dt: float, spec_factory: Callable[[], Any]) -> None:
    fill_stamp(msg.header.stamp, traj.t0)
    msg.dt, msg.status, msg.cost = _f32(dt), traj.status, _f32(traj.cost)
    for f in ("x", "y", "psi", "v", "kappa", "a", "d_left", "d_right"):
        setattr(msg, f, _f32s(getattr(traj, f)))
    specs = []
    for sp in traj.specs:
        m = spec_factory()
        m.track_id, m.hypothesis, m.kind = sp.track_id, sp.hypothesis, SPEC_KINDS.index(sp.kind)
        m.s_a, m.t_from, m.t_to = _f32(sp.s_a), _f32(sp.t_from), _f32(sp.t_to)
        specs.append(m)
    msg.specs = specs


def local_trajectory_from_msg(msg) -> LocalTrajectory:
    arr = lambda a: np.asarray(a, np.float64)
    specs = tuple(
        ConstraintSpec(s.track_id, s.hypothesis, SPEC_KINDS[s.kind], s.s_a, s.t_from, s.t_to)
        for s in msg.specs
    )
    x = arr(msg.x)
    return LocalTrajectory(
        np.arange(len(x)) * float(msg.dt), x, arr(msg.y), arr(msg.psi), arr(msg.v), arr(msg.kappa), arr(msg.a),
        msg.status, float(msg.cost), stamp_to_sec(msg.header.stamp), arr(msg.d_left), arr(msg.d_right), specs,
    )  # fmt: skip


def fill_maneuver(msg, m: Maneuver) -> None:
    msg.state, msg.target_lane, msg.v_target = m.state, m.target_lane, _f32(m.v_target)
    msg.s_stop = math.nan if m.s_stop is None else _f32(m.s_stop)
    msg.allow_leave_lane = m.allow_leave_lane
    msg.s_deadline = math.nan if m.s_deadline is None else _f32(m.s_deadline)


def fill_lane_plan(msg, plan: LanePlan) -> None:
    msg.segment_ids, msg.cues = list(plan.segments), list(plan.cues)
    fill_route(msg.route, plan.route)
    msg.goal.x, msg.goal.y = plan.goal
    msg.window_s_start = _f32s([w[0] for w in plan.windows])
    msg.window_s_end = _f32s([w[1] for w in plan.windows])
    msg.window_lane = [w[2] for w in plan.windows]


# --- msgns-style builders: SimpleNamespace trees shaped like the ROS messages -----------
def ns_header():
    return NS(stamp=NS(sec=0, nanosec=0), frame_id="")


def ns_odometry():
    xyz = lambda: NS(x=0.0, y=0.0, z=0.0)
    return NS(
        header=ns_header(), child_frame_id="",
        pose=NS(pose=NS(position=xyz(), orientation=NS(x=0.0, y=0.0, z=0.0, w=1.0))),
        twist=NS(twist=NS(linear=xyz(), angular=xyz())),
    )  # fmt: skip


def ns_track():
    xyz = lambda: NS(x=0.0, y=0.0, z=0.0)
    return NS(id=0, cls=0, position=xyz(), yaw=0.0, size=xyz(), velocity=xyz(), pos_cov=[0.0] * 4,
              yaw_rate=0.0, accel=0.0, model_probs=[0.0] * 3, cov=[0.0] * 49, score=0.0, coasting=False)  # fmt: skip


def ns_marker():
    xyz = lambda: NS(x=0.0, y=0.0, z=0.0)
    return NS(header=ns_header(), ns="", id=0, type=0, action=0, text="", points=[],
              pose=NS(position=xyz(), orientation=NS(x=0.0, y=0.0, z=0.0, w=1.0)),
              scale=xyz(), color=NS(r=0.0, g=0.0, b=0.0, a=0.0))  # fmt: skip


def ns_track_array():
    return NS(header=ns_header(), tracks=[])


def ns_predicted_object():
    return NS(track_id=0, cls=0, size=NS(x=0.0, y=0.0, z=0.0), prob=[], x=[], y=[], psi=[], radius=[])


def ns_predicted_array():
    return NS(header=ns_header(), objects=[])


def ns_traffic_context():
    return NS(header=ns_header(), light_state=0, **dict.fromkeys(F32_FIELDS["TrafficContext"], 0.0))


def ns_route_info():
    return NS(header=ns_header(), x=[], y=[], speed_limit=[], lane_width=[])


def ns_constraint_spec():
    return NS(track_id=0, hypothesis=0, kind=0, s_a=0.0, t_from=0.0, t_to=0.0)


def ns_local_trajectory():
    return NS(header=ns_header(), dt=0.0, status="", cost=0.0, specs=[],
              **{f: [] for f in ("x", "y", "psi", "v", "kappa", "a", "d_left", "d_right")})  # fmt: skip


def ns_maneuver():
    return NS(header=ns_header(), state="", target_lane=0, v_target=0.0, s_stop=0.0,
              allow_leave_lane=False, s_deadline=0.0)  # fmt: skip


def ns_lane_plan():
    return NS(header=ns_header(), segment_ids=[], cues=[], route=ns_route_info(), goal=NS(x=0.0, y=0.0, z=0.0),
              window_s_start=[], window_s_end=[], window_lane=[])  # fmt: skip


def ns_feature_vector():
    return NS(header=ns_header(), raw=[0.0] * 24, normalized=[0.0] * 24, mu_est=0.0, route_s=0.0, source="")


def ns_policy_action():
    return NS(header=ns_header(), alpha_v=0.0, delta_y=0.0, brake=0.0, policy_hash="")


def ns_pointcloud2():
    return NS(header=ns_header(), height=0, width=0, fields=[], is_bigendian=False, point_step=0,
              row_step=0, data=b"", is_dense=True)  # fmt: skip


def ns_field():
    return NS(name="", offset=0, datatype=0, count=1)


# --- parity helpers (ECC-22): what the ROS path does to an observation ----------------
def roundtrip_observation(
    obs: Observation, source: str = "ground_truth", unwrap: HeadingUnwrapper | None = None
) -> Observation:
    """Apply what mpc_node sees: Odometry quaternion and stamp, float32 Track and TrafficContext fields."""
    om = ns_odometry()
    fill_odometry(om, obs.ego, "map", "base_link")
    fill_stamp(om.header.stamp, obs.ego.t)
    ego = ego_from_odometry(om, unwrap or HeadingUnwrapper(prev=obs.ego.psi))
    tm = ns_track_array()
    fill_track_array(tm, obs.objects, ns_track)
    cm = ns_traffic_context()
    fill_context(cm, obs.context)
    return Observation(ego, objects_from_track_array(tm), context_from_msg(cm), math.nan, source)


def roundtrip_action(a: PolicyAction) -> PolicyAction:
    m = ns_policy_action()
    fill_action(m, a, "")
    return action_from_msg(m)


def roundtrip_route(route: Route) -> Route:
    m = ns_route_info()
    fill_route(m, route)
    return route_from_msg(m)
