"""Bridge publish benchmark on fake sensor data (run in the ROS container).

Builds CarlaBridge, feeds FakeRigData to `_publish_sensors` and times it per tick and per sensor. A second process
subscribes to every published topic, so DDS serialisation and delivery are inside the number.
`--setter bytes` swaps in the pre-fix image setter (msg.data = arr.tobytes()) here, not in the node."""

import argparse
import json
import multiprocessing as mp
import time
from pathlib import Path


def _count(topics, ready, stop, out) -> None:  # subscriber process
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from rosidl_runtime_py.utilities import get_message

    rclpy.init()
    node, got = rclpy.create_node("bench_sub"), dict.fromkeys(topics, 0)
    for topic, typ in topics.items():

        def cb(_, k=topic):
            got[k] += 1

        node.create_subscription(get_message(typ), topic, cb, qos_profile_sensor_data)
    ready.set()
    while not stop.is_set():
        rclpy.spin_once(node, timeout_sec=0.05)
    out.put(got)


def _bytes_image(arr, encoding, stamp, frame="camera_front_optical"):  # the pre-fix setter, fd23f51^
    from sensor_msgs.msg import Image

    msg = Image()
    msg.header.stamp, msg.header.frame_id = stamp, frame
    msg.height, msg.width, msg.encoding = arr.shape[0], arr.shape[1], encoding
    msg.is_bigendian, msg.step = 0, arr.shape[1] * (arr.shape[2] if arr.ndim == 3 else 1) * arr.itemsize
    msg.data = arr.tobytes()
    return msg


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rig", required=True)
    ap.add_argument("--ticks", type=int, default=200)
    ap.add_argument("--setter", choices=("array", "bytes"), default="array")
    ap.add_argument("--size", default="1280x720", help="camera WxH")
    ap.add_argument("--lidar-points", type=int, default=65000)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import rclpy
    from hybrid_av_nodes.carla_bridge import CarlaBridge, p50_p99
    from hybrid_av_nodes.fake_sensors import FakeRigData

    w, h = a.size.split("x")
    ctx = mp.get_context("spawn")
    rclpy.init(args=["--ros-args", "-p", f"sensors:={a.rig}"])
    node = CarlaBridge()
    if a.setter == "bytes":
        node._image = _bytes_image
    topics = {
        p.topic_name: f"{p.msg_type.__module__.split('.')[0]}/msg/{p.msg_type.__name__}"
        for p in node.publishers
        if p.topic_name.startswith("/carla/ego/")
        and p.topic_name.rsplit("/", 1)[-1] not in ("route", "command")
    }
    ready, stop, out = ctx.Event(), ctx.Event(), ctx.Queue()
    sub = ctx.Process(target=_count, args=(topics, ready, stop, out))
    sub.start()
    ready.wait(30)
    time.sleep(2.0)  # discovery

    fake = FakeRigData(a.rig, n_lidar_points=a.lidar_points)
    for s in fake.specs:
        if "image_size_x" in s.attributes:
            s.attributes["image_size_x"], s.attributes["image_size_y"] = w, h
    total = []
    for k in range(a.ticks):
        data, t = fake.frame(k, 0.05 * k), 0.05 * k  # data built outside the timer
        stamp = node.get_clock().now().to_msg()
        t0 = time.perf_counter()
        node._publish_sensors(data, stamp, t, k)
        total.append((time.perf_counter() - t0) * 1e3)
    time.sleep(1.0)
    stop.set()
    received = out.get(timeout=30)
    sub.join(10)
    node.destroy_node()
    rclpy.shutdown()

    res = {
        "rig": Path(a.rig).name, "setter": a.setter, "ticks": a.ticks, "size": a.size, "lidar_points": a.lidar_points,
        "total_p50_ms": p50_p99(total)["p50"], "total_p99_ms": p50_p99(total)["p99"],
        "per_sensor": {k: p50_p99(v) for k, v in node.publish_by_sensor_ms.items()},
        "received": received,
    }  # fmt: skip
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2))
    print(json.dumps({k: v for k, v in res.items() if k != "received"}, indent=2))


if __name__ == "__main__":
    main()
