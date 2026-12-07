"""planner_node: global plan, behaviour and Frenet lattice at 10 Hz on the sim clock; serves SetGoal."""

import rclpy
from hybrid_av_msgs.msg import ConstraintSpec, LanePlan, LocalTrajectory, Maneuver, TrackArray, TrafficContext
from hybrid_av_msgs.srv import SetGoal
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

from hybrid_av.config import load_dataclass
from hybrid_av.planning.behavior import BehaviorConfig
from hybrid_av.planning.lane_graph import LaneGraph
from hybrid_av.planning.lattice import LatticeConfig
from hybrid_av.vehicle.params import VehicleParams
from hybrid_av_nodes import convert as C
from hybrid_av_nodes.health import attach_health
from hybrid_av_nodes.planner_core import PlannerCore

_INPUTS = {
    "ground_truth": ("/carla/ego/ground_truth/odom", "/carla/ground_truth/objects"),
    "perception": ("/localization/ego_state", "/perception/tracks3d"),
}
PERIOD_S = 0.1


class PlannerNode(Node):
    def __init__(self) -> None:
        super().__init__("planner_node")
        p = self.declare_parameter
        mode = p("mode", "ground_truth").value
        if mode not in _INPUTS:
            raise ValueError(f"mode must be ground_truth or perception, got {mode!r}")
        graph_path = p("lane_graph", "").value
        if not graph_path:
            raise ValueError("parameter lane_graph (LaneGraph json) is required")
        load = lambda cls, path: load_dataclass(cls, path) if path else cls()
        vehicle = p("vehicle", "").value
        self.core = PlannerCore(
            LaneGraph.from_json(graph_path),
            VehicleParams.from_yaml(vehicle) if vehicle else VehicleParams(),
            load(LatticeConfig, p("lattice", "").value),
            load(BehaviorConfig, p("behavior", "").value),
        )
        self.mu_est = float(p("mu_est", 0.9).value)  # shortcut: fixed until the features topic feeds it
        goal = p("goal", "").value  # "x,y": plan once the first ego state arrives; empty: wait for SetGoal
        self.pending_goal = tuple(float(v) for v in goal.split(",")) if goal else None
        self.unwrap, self.ego, self.objects, self.ctx, self.t_last = (
            C.HeadingUnwrapper(),
            None,
            (),
            None,
            None,
        )
        self.health = attach_health(self, deadline_ms=float(p("deadline_ms", 50.0).value))
        reliable = lambda depth: QoSProfile(reliability=ReliabilityPolicy.RELIABLE, depth=depth)
        ego_topic, objects_topic = _INPUTS[mode]
        self.create_subscription(Odometry, ego_topic, self._on_ego, reliable(10))
        self.create_subscription(TrackArray, objects_topic, self._on_objects, reliable(10))
        self.create_subscription(TrafficContext, "/carla/ego/traffic_context", self._on_ctx, reliable(10))
        latched = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL, depth=1
        )
        self.plan_pub = self.create_publisher(LanePlan, "/planning/lane_plan", latched)
        self.man_pub = self.create_publisher(Maneuver, "/planning/maneuver", reliable(10))
        self.traj_pub = self.create_publisher(LocalTrajectory, "/planning/local_trajectory", reliable(10))
        self.create_service(SetGoal, "/planning/set_goal", self._on_set_goal)

    def _on_objects(self, m) -> None:
        self.objects = C.objects_from_track_array(m)

    def _on_ctx(self, m) -> None:
        self.ctx = C.context_from_msg(m)

    def _publish_plan(self, plan, stamp) -> None:
        m = LanePlan()
        m.header.stamp = stamp
        C.fill_lane_plan(m, plan)
        self.plan_pub.publish(m)

    def _set_goal(self, goal, stamp) -> float | None:
        plan = self.core.set_goal(self.ego, goal)
        if plan is None:
            return None
        self._publish_plan(plan, stamp)
        return plan.route.length

    def _on_set_goal(self, req, res):
        res.success, res.route_length = False, 0.0
        if self.ego is not None:
            length = self._set_goal((req.goal.x, req.goal.y), self.stamp)
            if length is not None:
                res.success, res.route_length = True, float(length)
        return res

    def _on_ego(self, m) -> None:
        self.ego, self.stamp = C.ego_from_odometry(m, self.unwrap), m.header.stamp
        if self.pending_goal is not None:
            goal, self.pending_goal = self.pending_goal, None
            if self._set_goal(goal, m.header.stamp) is None:
                self.get_logger().error(f"goal {goal} is unreachable")
        if self.core.plan is None or self.ctx is None:
            return
        if self.t_last is not None and self.ego.t - self.t_last < PERIOD_S - 1e-6:
            return  # the ego arrives at 20 Hz, the planner runs at 10 Hz
        self.t_last = self.ego.t
        with self.health.measure(m.header.stamp):
            man, traj, new_plan = self.core.step(self.ego, self.objects, self.ctx, self.mu_est)
            if new_plan is not None:
                self._publish_plan(new_plan, m.header.stamp)
            mm = Maneuver()
            mm.header.stamp = m.header.stamp
            C.fill_maneuver(mm, man)
            self.man_pub.publish(mm)
            tm = LocalTrajectory()
            C.fill_local_trajectory(tm, traj, PERIOD_S, ConstraintSpec)
            self.traj_pub.publish(tm)


def main() -> None:
    rclpy.init()
    node = PlannerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()
