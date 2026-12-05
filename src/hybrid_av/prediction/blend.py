"""Blend physics into lane hypotheses and assemble PredictedObject (topics/prediction.md 4.3)."""

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from hybrid_av.prediction.lane_aligned import LanePredConfig, lane_hypotheses, road_edge_from_graph
from hybrid_av.prediction.pedestrian import PedestrianConfig, predict_pedestrian
from hybrid_av.prediction.physics import PhysicsConfig, rollout_physics_models_batch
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


def predict_objects(details: Sequence[TrackDetail], graph, cfg: PredictionConfig) -> list[PredictedObject]:
    """One tick: the vehicle physics rollouts and the lane-graph matching run batched in numpy (PRD-09)."""
    cars = [d for d in details if d.obj.cls != ObjectClass.PEDESTRIAN]
    near, edge, lanes = {}, None, {}
    if graph is not None and details:
        o = [d.obj for d in details]
        xy, vel = np.array([[q.x, q.y] for q in o]), np.array([[q.vx, q.vy] for q in o])
        psi = np.where(np.hypot(*vel.T) > 1.0, np.arctan2(vel[:, 1], vel[:, 0]), [q.yaw for q in o])
        closest, by_psi = graph.nearest_pair(xy, psi)
        near = {id(d): (s, c) for d, s, c in zip(details, by_psi.tolist(), closest.tolist())}
        if len(cars) < len(details):
            edge = road_edge_from_graph(graph, {(q.x, q.y): c for q, c in zip(o, closest.tolist())})
        lanes = {
            id(d): lane_hypotheses(d, graph, cfg.lane, physics=cfg.physics, near=near[id(d)]) for d in cars
        }
    # per-model hypotheses (D6); an object with lane hypotheses blends them with its most probable model only
    phys = iter(
        rollout_physics_models_batch(cars, cfg.physics, top_only=[bool(lanes.get(id(d))) for d in cars])
        if cars
        else []
    )
    out = []
    for d in details:
        o = d.obj
        if o.cls == ObjectClass.PEDESTRIAN:
            hyps = predict_pedestrian(d, edge, cfg.pedestrian)
        else:
            ph, ln = next(phys), lanes.get(id(d))
            hyps = blend(ph[0], ln, cfg.t_blend) if ln else tuple(ph)
        out.append(PredictedObject(o.id, o.cls, (o.length, o.width, o.height), hyps))
    return out


def predict_object(detail: TrackDetail, graph, cfg: PredictionConfig) -> PredictedObject:
    return predict_objects([detail], graph, cfg)[0]
