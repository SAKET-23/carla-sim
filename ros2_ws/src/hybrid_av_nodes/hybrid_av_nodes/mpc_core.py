"""mpc_node's logic around the single AutonomyStack. Pure core: no rclpy."""

from hybrid_av.features.extractor import FeatureFrame
from hybrid_av.planning.route import Route
from hybrid_av.safety.supervisor import SupervisorOutput
from hybrid_av.stack import AutonomyStack, StackOutput
from hybrid_av.types import Observation, PolicyAction

SILENT_TICKS = 6  # 3 supervisor periods (10 Hz) at the 20 Hz loop
_SILENT = SupervisorOutput("MRM_IMMEDIATE", "supervisor_silent", 0.0, 1.0, 1.0, "in_lane_stop", True)


class MpcCore:
    def __init__(self, stack: AutonomyStack, policy_period: int = 2, supervisor: str = "off") -> None:
        """`supervisor` off | l3 | l4: anything but off follows /safety/supervisor and stops when it goes silent."""
        self.stack, self.policy_period, self.supervisor = stack, policy_period, supervisor
        self.sup: SupervisorOutput | None = None
        self.mu_odd: float | None = (
            None  # /safety/odd's friction once seen; the stack's safety layers read it
        )
        self.sup_tick = (
            0  # tick of the last message (0 until the first: a supervisor that never speaks counts too)
        )

    def on_route(self, route: Route) -> None:
        self.stack.reset(route)

    def on_trajectory(self, traj) -> None:
        self.stack.ext_traj = traj  # the stack uses it while it is fresh, else the route reference

    def on_supervisor(self, sup: SupervisorOutput, tick: int) -> None:
        self.sup, self.sup_tick = sup, tick

    def on_odd(self, mu_est: float) -> None:
        self.mu_odd = mu_est

    def features(self, obs: Observation) -> FeatureFrame:
        return self.stack.features(obs)

    def needs_action(self, tick: int) -> bool:
        return tick % self.policy_period == 0

    def act(self, obs: Observation, action: PolicyAction, frame: FeatureFrame, tick: int = 0) -> StackOutput:
        if self.supervisor == "off":
            return self.stack.act(obs, action, frame, mu_odd=self.mu_odd)
        silent = tick - self.sup_tick >= SILENT_TICKS
        return self.stack.act(obs, action, frame, sup=_SILENT if silent else self.sup, mu_odd=self.mu_odd)
