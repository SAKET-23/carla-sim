"""stack.launch.py: the hybrid_av ROS 2 graph (interfaces.md section 14) on LiteSim or CARLA."""

import os
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, OpaqueFunction, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch_ros.actions import Node

ARGS = {  # name -> default; empty string means "not set"
    "sim": "carla",
    "mode": "ground_truth",
    "policy": "constant",
    "scenario": "nominal",
    "seed": "100000",
    "seg_backend": "gt",
    "det_backend": "gt",
    "foxglove": "true",
    "kiss_icp": "",  # empty: true iff mode == perception
    "max_ticks": "0",
    "result_path": "",
    "seg_config": "",  # empty: configs/perception/segmentation.yaml of the repo
    "det_config": "",  # empty: configs/perception/detection3d.yaml
    "tracker_config": "",  # empty: configs/tracking/default.yaml
    "use_radar": "true",
    "rig": "",  # "" or v1: carla_rig.yaml of the repo ($HYBRID_AV_ROOT, else found from the source tree); v2; slam_capture; else a path
    "rig_groups": "",  # comma-separated rig groups to spawn; empty: every enabled sensor
    "town": "",  # carla only; empty: the route's town
    "routes": "",  # carla only; carla_routes.yaml; empty: the repo's
    "weather": "",  # carla only; a traffic.WEATHER preset or a JSON dict of WeatherParameters fields; empty: scenario default
    "bg_vehicles": "0",  # carla only; background Traffic Manager vehicles
    "bg_walkers": "0",
    "fleet": "0",  # carla only; 0-4 fleet mapper vehicles (bridge publishes /fleet/v<i>/...)
    "fleet_spawns": "",  # "x,y,yaw;..." library frame; empty: map spawn points
    "filter": "cv",  # cv | imm: tracker_node filter; imm also loads configs/tracking/imm.yaml and starts prediction_node
    "mapping": "off",  # off | local | local+fleet; local+fleet starts fleet_map_node
    "localization": "ground_truth",  # ground_truth | kiss | fused
    "paint": "none",  # none | onehot | scores | oracle: PointPainting in detection_node
    "supervisor": "off",  # off | l3 | l4: the ODD supervisor node
    "controller": "ltv",  # ltv | nmpc: the acados NMPC needs the nmpc extra and ACADOS_SOURCE_DIR
    "planner": "route",  # route | frenet: frenet starts planner_node and mpc_node follows /planning/local_trajectory
    "goal": "route",  # route | x,y: planner_node's goal (frenet only); route: wait for the SetGoal service
    "lane_graph": "",  # frenet only: LaneGraph json for planner_node
    "safety": "off",  # off | on: fallback chain and AEB in mpc_node, watchdog_node, bridge late-command stop; on when supervisor != off
}


def _repo_path(rel: str) -> str:
    root = os.environ.get("HYBRID_AV_ROOT")
    if root:
        return str(Path(root) / rel)
    here = Path(__file__).resolve()  # symlink-install: this is the file in the source tree
    for parent in here.parents:
        if (parent / rel).exists():
            return str(parent / rel)
    raise RuntimeError(f"{rel} not found: set HYBRID_AV_ROOT or pass the matching launch argument")


RIGS = {
    "": "carla_rig.yaml",
    "v1": "carla_rig.yaml",
    "v2": "carla_rig_v2.yaml",
    "slam_capture": "slam_capture.yaml",
}


def _rig_path(rig: str) -> str:
    return str(Path(_repo_path("configs/sensors")) / RIGS[rig]) if rig in RIGS else rig


def _truthy(v: str) -> bool:
    return v.lower() in ("1", "true", "yes", "on")


def _watched(perception: bool, fused: bool, planner: bool = False) -> list[str]:
    """The watchdog.yaml nodes this launch starts (the config keeps their deadlines)."""
    return [
        "fusion_localization_node" if fused else "localization_node",
        "mpc_node",
        *(["planner_node"] if planner else []),
        *(["detection_node", "tracker_node"] if perception else []),
    ]


def _nodes(context):
    a = {k: context.launch_configurations[k] for k in ARGS}
    if a["sim"] not in ("litesim", "carla"):
        raise RuntimeError(f"sim must be litesim or carla, got {a['sim']!r}")
    if a["mode"] not in ("ground_truth", "perception"):
        raise RuntimeError(f"mode must be ground_truth or perception, got {a['mode']!r}")
    if a["supervisor"] not in ("off", "l3", "l4"):
        raise RuntimeError(f"supervisor must be off, l3 or l4, got {a['supervisor']!r}")
    if a["controller"] not in ("ltv", "nmpc"):
        raise RuntimeError(f"controller must be ltv or nmpc, got {a['controller']!r}")
    if a["safety"] not in ("off", "on"):
        raise RuntimeError(f"safety must be off or on, got {a['safety']!r}")
    safety = a["safety"] == "on" or a["supervisor"] != "off"
    if a["planner"] not in ("route", "frenet"):
        raise RuntimeError(f"planner must be route or frenet, got {a['planner']!r}")
    frenet = a["planner"] == "frenet"
    if a["filter"] not in ("cv", "imm"):
        raise RuntimeError(f"filter must be cv or imm, got {a['filter']!r}")
    if a["mapping"] not in ("off", "local", "local+fleet"):
        raise RuntimeError(f"mapping must be off, local or local+fleet, got {a['mapping']!r}")
    if not 0 <= int(a["fleet"]) <= 4 or (int(a["fleet"]) and a["sim"] != "carla"):
        raise RuntimeError(f"fleet must be 0-4 and needs sim:=carla, got {a['fleet']!r}")
    perception = a["mode"] == "perception"
    imm = a["filter"] == "imm"
    if perception and a["sim"] == "litesim":
        raise RuntimeError("perception mode needs sim:=carla (LiteSim has no sensors)")
    rig = _rig_path(a["rig"])
    if a["localization"] not in ("ground_truth", "kiss", "fused"):
        raise RuntimeError(f"localization must be ground_truth, kiss or fused, got {a['localization']!r}")
    fused = a["localization"] == "fused"
    kiss = _truthy(a["kiss_icp"]) if a["kiss_icp"] else (perception or a["localization"] != "ground_truth")

    sim_time = {"use_sim_time": True}

    def node(package, executable, name=None, **params):
        return Node(
            package=package, executable=executable, name=name or executable, output="screen",
            parameters=[{**sim_time, **params}],
        )  # fmt: skip

    owner_params = {
        "scenario": a["scenario"], "seed": int(a["seed"]), "max_ticks": int(a["max_ticks"]),
        "result_path": a["result_path"],
        **({"command_timeout": 0.2, "late_stop_after": 3} if safety else {}),
    }  # fmt: skip
    owner = Node(  # the tick owner publishes /clock: no use_sim_time
        package="hybrid_av_nodes", executable="litesim_node" if a["sim"] == "litesim" else "carla_bridge",
        name="litesim_node" if a["sim"] == "litesim" else "carla_bridge", output="screen",
        parameters=[{**owner_params, "strict_peers": True, **({"sensors": rig, "groups": a["rig_groups"], "town": a["town"], "routes": a["routes"],
                                                   "weather": a["weather"],
                                                   "bg_vehicles": int(a["bg_vehicles"]),
                                                   "bg_walkers": int(a["bg_walkers"]),
                                                   **({"fleet": int(a["fleet"]), "fleet_spawns": a["fleet_spawns"]} if int(a["fleet"]) else {})} if a["sim"] == "carla" else {})}],
    )  # fmt: skip
    actions = [
        node("hybrid_av_bringup", "static_tf", rig=rig),
        node("hybrid_av_nodes", "policy_node", policy=a["policy"]),
        node("hybrid_av_nodes", "mpc_node", mode=a["mode"], peer_wait_s=30.0, controller=a["controller"],
             safety="on" if safety else "off", planner=a["planner"],
             **({"action_timeout": 0.15} if safety else {})),  # < the tick loop command_timeout (0.2 s)
    ]  # fmt: skip
    if frenet:
        actions.append(node("hybrid_av_nodes", "planner_node", mode=a["mode"], lane_graph=a["lane_graph"],
                            goal="" if a["goal"] == "route" else a["goal"]))  # fmt: skip
    if safety:  # watch only what this launch starts: absent nodes would read DEAD (and can trigger an MRM)
        actions.append(
            node(
                "hybrid_av_nodes",
                "watchdog_node",
                watch=",".join(_watched(perception, fused, frenet)),
                sensors=a["sim"] == "carla",
            )  # LiteSim has no sensor heartbeats: they would read lost
        )
    if fused:  # publishes /localization/ego_state and the TF itself
        actions.append(node("hybrid_av_nodes", "fusion_localization_node"))
    else:
        actions.append(node("hybrid_av_nodes", "localization_node", mode=a["mode"], kiss_icp=kiss))
    if a["supervisor"] != "off":
        actions.append(node("hybrid_av_nodes", "supervisor_node", mode=a["supervisor"]))
    if perception:
        seg_cfg = a["seg_config"] or _repo_path("configs/perception/segmentation.yaml")
        det_cfg = a["det_config"] or _repo_path("configs/perception/detection3d.yaml")
        trk_cfg = a["tracker_config"] or _repo_path("configs/tracking/default.yaml")
        actions += [
            node("hybrid_av_nodes", "segmentation_node", backend=a["seg_backend"], config=seg_cfg),
            node("hybrid_av_nodes", "detection_node", backend=a["det_backend"], rig=rig, config=det_cfg, paint=a["paint"], seg_config=seg_cfg),
            node("hybrid_av_nodes", "tracker_node", mode=a["mode"], rig=rig, groups=a["rig_groups"], config=trk_cfg,
                 use_radar=_truthy(a["use_radar"]),
                 **({"filter": "imm", "imm_config": _repo_path("configs/tracking/imm.yaml")} if imm else {})),
        ]  # fmt: skip
    if imm:
        actions.append(node("hybrid_av_nodes", "prediction_node"))
    if a["mapping"] != "off":
        actions.append(node("hybrid_av_nodes", "mapping_node", rig=rig, config=_repo_path("configs/mapping.yaml"),
                            fleet=a["mapping"] == "local+fleet"))  # fmt: skip
    if a["mapping"] == "local+fleet":
        actions.append(node("hybrid_av_nodes", "fleet_map_node", fleet=int(a["fleet"])))
    if kiss:
        actions.append(
            Node(
                package="kiss_icp",
                executable="kiss_icp_node",
                name="kiss_icp_node",
                output="screen",
                parameters=[
                    os.path.join(get_package_share_directory("hybrid_av_bringup"), "config", "kiss_icp.yaml"),
                    sim_time,
                    {
                        "publish_odom_tf": perception and not fused
                    },  # ground_truth and fused: our node owns odom -> base_link
                ],
                remappings=[("pointcloud_topic", "/carla/ego/lidar/points")],
            )
        )
    if _truthy(a["foxglove"]):
        actions += [
            node("foxglove_bridge", "foxglove_bridge", port=8765),
            Node(
                package="topic_tools",
                executable="throttle",
                name="camera_throttle",
                output="screen",
                arguments=["messages", "/carla/ego/camera/front/image", "5.0", "/viz/camera_throttled"],
                parameters=[sim_time],
            ),
        ]
    # the tick owner starts last so the peers exist; the launch ends when it exits
    return [*actions, owner,
            RegisterEventHandler(OnProcessExit(target_action=owner, on_exit=[EmitEvent(event=Shutdown())]))]  # fmt: skip


def generate_launch_description():
    return LaunchDescription(
        [DeclareLaunchArgument(k, default_value=v) for k, v in ARGS.items()]
        + [OpaqueFunction(function=_nodes)]
    )
