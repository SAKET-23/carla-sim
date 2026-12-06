"""planner_node's logic: global plan, behaviour state machine and Frenet lattice in one process. Pure core: no rclpy."""

from dataclasses import replace

import numpy as np

from hybrid_av.planning.behavior import BehaviorConfig, BehaviorPlanner
from hybrid_av.planning.global_planner import GlobalPlanner, GlobalPlannerConfig
from hybrid_av.planning.lane_graph import LaneGraph
from hybrid_av.planning.lattice import FrenetPlanner, LatticeConfig
from hybrid_av.planning.world_model import WorldModel
from hybrid_av.stack import _cv_predictions
from hybrid_av.types import (
    EgoState,
    LanePlan,
    LocalTrajectory,
    Maneuver,
    ObjectState,
    OddStatus,
    TrafficContext,
)
from hybrid_av.vehicle.params import VehicleParams


class PlannerCore:
    def __init__(
        self,
        graph: LaneGraph,
        params: VehicleParams,
        lattice_cfg: LatticeConfig | None = None,
        behavior_cfg: BehaviorConfig | None = None,
        gp_cfg: GlobalPlannerConfig | None = None,
    ) -> None:
        self.graph = graph
        self.gp = GlobalPlanner(graph, gp_cfg or GlobalPlannerConfig())
        self.behavior = BehaviorPlanner(behavior_cfg or BehaviorConfig(), graph, self.gp)
        self.lattice = FrenetPlanner(params, lattice_cfg or LatticeConfig())
        self.plan: LanePlan | None = None

    def set_goal(self, ego: EgoState, goal: tuple[float, float]) -> LanePlan | None:
        """Route from the ego pose to `goal`; None (state unchanged) when there is none."""
        plan = self.gp.plan(ego.x, ego.y, ego.psi, goal)
        if plan is not None:
            self.plan = plan
            self.behavior.reset()
            self.lattice.reset()
        return plan

    def step(
        self, ego: EgoState, objects: tuple[ObjectState, ...], ctx: TrafficContext, mu_est: float = 0.9
    ) -> tuple[Maneuver, LocalTrajectory, LanePlan | None]:
        """One planner tick (10 Hz). The third item is the new LanePlan when this tick re-planned, else None.
        shortcut: constant-velocity predictions of ground-truth objects, no policy alpha_v and no supervisor input
        (X3 and X7 add them)."""
        if self.plan is None:
            raise RuntimeError("no goal: call set_goal first")
        lane = self.graph.nearest_segment(ego.x, ego.y, ego.psi)
        odd = OddStatus(True, (), mu_est, 0.0)
        world = WorldModel(ego, self.plan, lane, (), _cv_predictions(objects, ego), None, ctx, mu_est, odd)
        new_plan = None
        if self.behavior.replan_needed or self.gp.needs_replan((ego.x, ego.y), self.plan, ego.t):
            new_plan = self.behavior.replan(world)  # also clears replan_needed
            if new_plan is not None:
                self.plan = new_plan
                world = replace(world, plan=new_plan)
        m = self.behavior.step(world, ego.t)
        rt = self.plan.route
        if m.target_lane != lane:  # the lattice plans in the target lane's frame (same as AutonomyStack)
            rt = self.behavior._seg_route(m.target_lane)
            if m.s_stop is not None:
                p = self.plan.route.sample(np.array([m.s_stop]))
                m = replace(m, s_stop=rt.project(float(p["x"][0]), float(p["y"][0])).s)
        world = replace(world, plan=replace(self.plan, route=rt))
        return m, self.lattice.plan(world, m, ego.t), new_plan
