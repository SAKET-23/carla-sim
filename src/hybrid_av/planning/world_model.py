"""WorldModel: what the planner sees each tick (02-architecture.md section 3)."""

from dataclasses import dataclass

from hybrid_av.types import (
    Costmap,
    EgoState,
    LanePlan,
    ObjectState,
    OddStatus,
    PredictedObject,
    TrafficContext,
)


@dataclass(frozen=True, slots=True)
class WorldModel:
    ego: EgoState
    plan: LanePlan
    lane: int
    tracks: tuple[ObjectState, ...]
    predictions: tuple[PredictedObject, ...]
    costmap: Costmap | None
    traffic: TrafficContext
    mu_est: float
    odd: OddStatus
