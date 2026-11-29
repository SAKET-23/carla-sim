"""rclpy's uint8[] setter takes a per-element Python check for bytes but returns early for array.array('B')."""

import array
import time

import pytest

Image = pytest.importorskip("sensor_msgs.msg").Image


def _best(f, n=3):
    ts = []
    for _ in range(n):
        t = time.perf_counter()
        f()
        ts.append(time.perf_counter() - t)
    return min(ts)


def test_array_setter_is_faster_than_bytes():
    raw = bytes(640 * 480 * 4)
    m = Image()

    def set_bytes():
        m.data = raw

    def set_array():
        m.data = array.array("B", raw)

    assert _best(set_array) * 5 < _best(set_bytes)
    assert bytes(m.data) == raw
