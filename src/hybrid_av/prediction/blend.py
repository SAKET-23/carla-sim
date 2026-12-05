"""Blend physics into lane hypotheses and assemble PredictedObject (topics/prediction.md 4.3)."""

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from hybrid_av.prediction.lane_aligned import LanePredConfig, lane_hypotheses, road_edge_from_graph
from hybrid_av.prediction.pedestrian import PedestrianConfig, predict_pedestrian
from hybrid_av.prediction.physics import PhysicsConfig, rollout_physics
from hybrid_av.types import Hypothesis, ObjectClass, PredictedObject, TrackDetail


@dataclass(frozen=True, slots=True)
class PredictionConfig:
    physics: PhysicsConfig = field(default_factory=PhysicsConfig)
    pedestrian: PedestrianConfig = field(default_factory=PedestrianConfig)
    lane: LanePredConfig = field(default_factory=LanePredConfig)
    t_blend: float = 1.0  # PRD-04


def blend(
    phys: Hypothesis, lanes: Sequence[Hypothesis], t_blend: float = 1.5, dt: float = 0.1
) -> tuple[Hypothesis, ...]:
    """w(t) = max(0, 1 - t / t_blend) on the physics path; no lane hypotheses gives the physics one alone."""
    if not lanes:
        return (phys,)
    w = np.maximum(0.0, 1.0 - np.arange(len(phys.x)) * dt / t_blend)
    return tuple(
        Hypothesis(
            h.prob,
            w * phys.x + (1 - w) * h.x,
            w * phys.y + (1 - w) * h.y,
            phys.psi + (1 - w) * ((h.psi - phys.psi + np.pi) % (2 * np.pi) - np.pi),
            w * phys.radius + (1 - w) * h.radius,
            None
            if phys.radius_across is None or h.radius_across is None
            else w * phys.radius_across + (1 - w) * h.radius_across,
        )
        for h in lanes
    )


def predict_object(detail: TrackDetail, graph, cfg: PredictionConfig) -> PredictedObject:
    o = detail.obj
    if o.cls == ObjectClass.PEDESTRIAN:
        hyps = predict_pedestrian(
            detail, None if graph is None else road_edge_from_graph(graph), cfg.pedestrian
        )
    else:
        lanes = [] if graph is None else lane_hypotheses(detail, graph, cfg.lane, physics=cfg.physics)
        hyps = blend(rollout_physics(detail, cfg.physics), lanes, cfg.t_blend)
    return PredictedObject(o.id, o.cls, (o.length, o.width, o.height), hyps)
