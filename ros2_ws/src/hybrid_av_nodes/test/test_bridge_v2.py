"""CarlaBridge publishes the rig-v2 sensors from FakeRigData; the v1 rig publishes the v1 topic set only (ROS dev container)."""

from pathlib import Path

import numpy as np
import pytest

rclpy = pytest.importorskip("rclpy")

from hybrid_av_nodes.carla_bridge import CarlaBridge
from hybrid_av_nodes.fake_sensors import FakeRigData
from hybrid_av_nodes.tracker_node import TrackerNode

pytestmark = pytest.mark.ros
SENSORS = Path(__file__).resolve().parents[4] / "configs" / "sensors"
V1, V2 = str(SENSORS / "carla_rig.yaml"), str(SENSORS / "carla_rig_v2.yaml")
V1_TOPICS = {
    "/carla/ego/camera/front/image", "/carla/ego/camera/front/camera_info",
    "/carla/ego/camera/front_semantic/image", "/carla/ego/lidar/points", "/carla/ego/imu",
    *(f"/carla/ego/radar/{s}" for s in ("front", "rear", "left", "right")),
}  # fmt: skip
V2_NEW = {
    "/carla/ego/camera/front_right/image", "/carla/ego/camera/front_right/camera_info",
    "/carla/ego/camera/front_depth/image", "/carla/ego/camera/front_instance/image",
    "/carla/ego/camera/front_instance/camera_info", "/carla/ego/gnss",
    *(f"/carla/ego/radar/{s}" for s in ("front_left", "front_right", "rear_left", "rear_right")),
}  # fmt: skip
NOT_SENSORS = ("odom", "wheel_odom", "route", "command", "traffic_context", "objects")


@pytest.fixture
def node_of():
    made = []

    def make(cls, **params):
        rclpy.init(args=["--ros-args", *(a for k, v in params.items() for a in ("-p", f"{k}:={v}"))])
        made.append(cls())
        return made[0]

    yield make
    for n in made:
        n.destroy_node()
    rclpy.shutdown()


def sensor_topics(node) -> set[str]:
    return {
        p.topic_name
        for p in node.publishers
        if p.topic_name.startswith("/carla/ego/") and p.topic_name.rsplit("/", 1)[-1] not in NOT_SENSORS
    }


def publish_frames(node, rig: str, groups=None, n: int = 2) -> dict[str, list]:
    got: dict[str, list] = {}
    for p in node.publishers:
        p.publish = lambda m, t=p.topic_name: got.setdefault(t, []).append(m)
    fake = FakeRigData(rig, n_lidar_points=2000, groups=groups)
    for k in range(n):
        node._publish_sensors(fake.frame(k, 0.05 * k), node.get_clock().now().to_msg(), 0.05 * k, k)
    return got


def test_bridge_publishes_v2_topics(node_of):
    node = node_of(CarlaBridge, sensors=V2)
    assert (
        sensor_topics(node)
        == (V1_TOPICS - {f"/carla/ego/radar/{s}" for s in ("rear", "left", "right")}) | V2_NEW
    )
    got = publish_frames(node, V2)
    assert set(got) == sensor_topics(node)
    right = got["/carla/ego/camera/front_right/image"][0]
    assert (right.encoding, right.width, right.height) == ("rgb8", 1280, 720)
    assert right.header.frame_id == "camera_front_right_optical"
    info = got["/carla/ego/camera/front_right/camera_info"][0]
    assert info.p[3] == pytest.approx(-640.0 * 0.54) and info.header.frame_id == "camera_front_right_optical"
    inst = got["/carla/ego/camera/front_instance/image"][0]
    assert inst.encoding == "bgra8" and inst.step == 1280 * 4
    stamps = {
        (m := got[t][0]).header.stamp.sec * 10**9 + m.header.stamp.nanosec
        for t in (
            "/carla/ego/camera/front/image", "/carla/ego/camera/front_right/image",
            "/carla/ego/camera/front_depth/image", "/carla/ego/camera/front_instance/image",
        )
    }  # fmt: skip
    assert len(stamps) == 1
    gnss = got["/carla/ego/gnss"][0]
    assert gnss.header.frame_id == "gnss" and gnss.latitude == pytest.approx(48.0, abs=1e-3)
    assert [f.name for f in got["/carla/ego/lidar/points"][0].fields] == [
        "x",
        "y",
        "z",
        "intensity",
        "ring",
        "time",
    ]


def test_depth_message_is_32fc1_metres(node_of):
    node = node_of(CarlaBridge, sensors=V2)
    got = publish_frames(node, V2, n=1)
    msg = got["/carla/ego/camera/front_depth/image"][0]
    assert msg.encoding == "32FC1" and msg.step == 1280 * 4 and msg.header.frame_id == "camera_front_optical"
    z = np.frombuffer(bytes(msg.data), np.float32).reshape(720, 1280)
    raw = np.frombuffer(FakeRigData(V2, 2000).frame(0, 0.0)["camera_front_depth"].raw_data, np.uint8).reshape(
        720, 1280, 4
    )
    expect = (raw[..., 2] + 256.0 * raw[..., 1] + 65536.0 * raw[..., 0]) / 16777215 * 1000
    assert np.allclose(z, expect, rtol=1e-6) and z.max() > 100  # not clipped to the camera range


def test_semantic_lidar_with_labels_group(node_of):
    node = node_of(CarlaBridge, sensors=V2, groups="labels")
    got = publish_frames(node, V2, groups={"labels"}, n=1)
    msg = got["/carla/ego/lidar_semantic/points"][0]
    assert [(f.name, f.datatype) for f in msg.fields] == [
        ("x", 7),
        ("y", 7),
        ("z", 7),
        ("tag", 6),
        ("index", 6),
    ]
    raw = FakeRigData(V2, 2000, groups={"labels"}).frame(0, 0.0)["lidar_semantic"].raw_data
    assert msg.width == 2000 and msg.point_step == 20 and len(raw) == 2000 * 24


def test_v1_rig_topics_unchanged(node_of):
    node = node_of(CarlaBridge, sensors=V1)
    assert sensor_topics(node) == V1_TOPICS
    assert set(publish_frames(node, V1)) == V1_TOPICS


def test_tracker_subscribes_to_rig_radars(node_of):
    node = node_of(TrackerNode, rig=V2)
    topics = {s.topic_name for s in node.subscriptions if "/radar/" in s.topic_name}
    assert topics == {
        f"/carla/ego/radar/{s}" for s in ("front", "front_left", "front_right", "rear_left", "rear_right")
    }
