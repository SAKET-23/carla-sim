"""Shared types; the contract is Plan/02-system-design/interfaces.md section 1."""

from dataclasses import dataclass
from enum import IntEnum
from typing import Literal

import numpy as np

from hybrid_av.planning.route import Route


class TrafficLightState(IntEnum):
    NONE = 0  # no light controlling the ego lane within 60 m
    GREEN = 1
    YELLOW = 2
    RED = 3


class ObjectClass(IntEnum):
    UNKNOWN = 0
    CAR = 1
    TRUCK = 2
    PEDESTRIAN = 3
    CYCLIST = 4


@dataclass(frozen=True, slots=True)
class EgoState:
    t: float  # sim time, s
    x: float  # world X, m
    y: float  # world Y, m
    psi: float  # heading, rad, unwrapped (continuous across laps)
    vx: float  # body longitudinal velocity, m/s
    vy: float  # body lateral velocity, m/s (left positive)
    r: float  # yaw rate, rad/s (CCW positive)
    ax: float = 0.0  # measured longitudinal acceleration, m/s²

    def as_mpc_vector(self) -> np.ndarray:
        """[vx, vy, r, x, y, psi], shape (6,)."""
        return np.array([self.vx, self.vy, self.r, self.x, self.y, self.psi], dtype=np.float64)


@dataclass(frozen=True, slots=True)
class ObjectState:
    id: int
    cls: ObjectClass
    x: float  # world frame centre, m
    y: float
    z: float  # box centre (world frame), m
    yaw: float  # world frame, rad
    length: float
    width: float
    height: float
    vx: float  # world frame velocity, m/s
    vy: float
    ax: float = 0.0  # world frame acceleration, m/s² (0 if unknown)
    ay: float = 0.0
    pos_cov: np.ndarray | None = None  # 2x2 world-frame position covariance (None = ground truth)
    yaw_rate: float = 0.0  # rad/s (0 if unknown)


@dataclass(frozen=True, slots=True)
class TrackDetail:
    """Tracker internals for prediction: 7-state [x, y, z, v, psi, psi_dot, a], covariance, model probabilities."""

    obj: ObjectState
    x: np.ndarray  # (7,)
    P: np.ndarray  # (7, 7)
    mu: np.ndarray  # (3,) over [CV, CA, CTRV]
    score: float
    coasting: bool
    xm: np.ndarray | None = None  # (3, 7) per-model states [CV, CA, CTRV] (D6); None for a plain CV track
    Pm: np.ndarray | None = None  # (3, 7, 7)


@dataclass(frozen=True, slots=True)
class TrafficContext:
    light_state: TrafficLightState
    dist_to_stop_line: float  # m along route to the stop line governing the light; inf if none
    dist_to_stop_sign: float  # m along route; inf if none within 100 m
    dist_to_junction: float  # m along route to entry of next junction; inf if none within 100 m
    speed_limit: float  # m/s
    lane_width: float  # m
    road_grade: float  # rad, positive uphill
    surface_roughness: float  # 0..1 surface-condition index (state-vector.md slot 7)


@dataclass(frozen=True, slots=True)
class Observation:
    """Everything the stack needs for one control step. Produced by any Sim backend or by the ROS graph."""

    ego: EgoState
    objects: tuple[ObjectState, ...]
    context: TrafficContext
    friction_true: float  # ground-truth μ under the ego (logging/eval only; never a policy input)
    source: Literal["ground_truth", "perception"]
    wetness: float | None = (
        None  # 0..1 road-wetness cue (LiteSim: the scenario's weather; CARLA: camera); None = no cue
    )


@dataclass(frozen=True, slots=True)
class Control:
    """MPC output in physical units."""

    delta: float  # front wheel steer, rad
    ax: float  # longitudinal acceleration command, m/s²


@dataclass(frozen=True, slots=True)
class ActuatorCommand:
    """What a simulator applies. Same semantics as carla.VehicleControl."""

    steer: float  # [-1, 1], positive = right turn in CARLA convention (converted in actuation.py)
    throttle: float  # [0, 1]
    brake: float  # [0, 1]


@dataclass(frozen=True, slots=True)
class PolicyAction:
    """Policy output after scaling. See policy-mlp.md for the tanh -> physical map."""

    alpha_v: float  # [0.0, 1.2] speed-limit multiplier
    delta_y: float  # [-3.5, 3.5] m lateral offset from route centreline, left positive
    brake: float  # [0, 1]; >= 0.5 means emergency stop request


# Planning types: contract is Plan/10-extension-l3l4/02-architecture.md section 3.


@dataclass(frozen=True, slots=True)
class LaneSegment:
    id: int
    road_id: int
    lane_id: int
    center: np.ndarray  # (M, 2) polyline, spacing <= 2 m
    width: np.ndarray  # (M,)
    speed_limit: float
    lane_type: Literal["driving", "shoulder", "parking", "bidirectional"]
    change_left: bool
    change_right: bool


@dataclass(frozen=True, slots=True)
class LanePlan:
    segments: tuple[int, ...]  # LaneSegment ids, in order
    route: Route  # stitched centre line
    cues: tuple[
        str, ...
    ]  # per segment: follow | turn_left | turn_right | lane_change_left | lane_change_right | merge
    goal: tuple[float, float]
    windows: tuple[
        tuple[float, float, int], ...
    ]  # (s_start, s_end, lane_segment_id) lane-change windows on route arc length


@dataclass(frozen=True, slots=True)
class Maneuver:
    state: str  # behaviour state name
    target_lane: int  # LaneSegment id
    v_target: float  # m/s
    s_stop: float | None  # arc length on LanePlan.route, or None
    allow_leave_lane: bool = False
    s_deadline: float | None = None  # m of LanePlan.route arc length


@dataclass(frozen=True, slots=True)
class ConstraintSpec:
    track_id: int
    hypothesis: int
    kind: Literal["yield", "keep_left", "keep_right"]
    s_a: float  # yield: arc length the ego CG must not pass, in the measure of Reference.s
    t_from: float  # s from LocalTrajectory.t0 (route mode: s from t_nodes[0])
    t_to: float


@dataclass(frozen=True, slots=True)
class LocalTrajectory:
    t: np.ndarray  # (K,) s from now, K = 41 at 0.1 s
    x: np.ndarray
    y: np.ndarray
    psi: np.ndarray
    v: np.ndarray
    kappa: np.ndarray
    a: np.ndarray
    status: Literal["ok", "stop", "no_solution"]
    cost: float
    t0: float  # simulation time at which t[0] applies
    d_left: np.ndarray  # (K,) signed lateral corridor bounds along the left normal, left positive
    d_right: np.ndarray
    specs: tuple[ConstraintSpec, ...]


@dataclass(frozen=True, slots=True)
class Corridor:
    # built by the controller on its own node times; N+1 rows, row 0 unused; both sides stored as n.p <= c
    n_left: np.ndarray  # (N+1, 2)
    c_left: np.ndarray  # (N+1,)
    n_right: np.ndarray
    c_right: np.ndarray


@dataclass(frozen=True, slots=True)
class Hypothesis:
    prob: float
    x: np.ndarray  # (31,) at 0.1 s
    y: np.ndarray
    psi: np.ndarray
    radius: (
        np.ndarray
    )  # (31,) inflation from covariance, m; the along-heading semi-axis when radius_across is set
    radius_across: np.ndarray | None = (
        None  # (31,) across-heading semi-axis of the 90 % ellipse; None: circle
    )


@dataclass(frozen=True, slots=True)
class PredictedObject:
    track_id: int
    cls: ObjectClass
    size: tuple[float, float, float]
    hypotheses: tuple[Hypothesis, ...]  # up to 3


@dataclass(frozen=True, slots=True)
class Costmap:
    cost: np.ndarray  # (H, W) uint8 0..254
    dynamic: np.ndarray  # (H, W) bool
    z_min: np.ndarray  # (H, W) float32, NaN = unknown
    z_max: np.ndarray
    res: float
    origin: tuple[float, float]  # odom xy of cell (0,0) corner
    stamp: float


@dataclass(frozen=True, slots=True)
class OddStatus:
    inside: bool
    violated: tuple[str, ...]
    mu_est: float
    loc_sigma: float
