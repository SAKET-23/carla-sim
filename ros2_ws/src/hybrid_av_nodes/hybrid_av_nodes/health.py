"""Per-node timing reports (02-architecture.md section 5). HealthStats and HealthReporter are pure; rclpy only in attach_health."""

import math
import time
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path

DEADLINES = Path(__file__).resolve().parents[4] / "configs/health/deadlines.yaml"


class HealthStats:
    def __init__(self, deadline_ms: float) -> None:
        self.deadline_ms = deadline_ms
        self._prev_start: float | None = None
        self._misses = 0

    def record(self, t_start: float, t_end: float, excluded_s: float = 0.0) -> tuple[float, float, int]:
        period = math.nan if self._prev_start is None else (t_start - self._prev_start) * 1e3
        self._prev_start = t_start
        compute = (t_end - t_start - excluded_s) * 1e3
        self._misses += compute > self.deadline_ms
        return period, compute, self._misses


class _Call:
    def __init__(self) -> None:
        self.excluded = 0.0

    def exclude(self, seconds: float) -> None:
        self.excluded += seconds


class HealthReporter:
    def __init__(self, node: str, deadline_ms: float, emit: Callable[..., None]) -> None:
        self.node, self._emit, self._stats = node, emit, HealthStats(deadline_ms)

    @contextmanager
    def measure(self, stamp):
        call, t0 = _Call(), time.perf_counter()
        try:
            yield call
        finally:
            period, compute, misses = self._stats.record(t0, time.perf_counter(), call.excluded)
            self._emit(stamp, self.node, period, compute, misses)


def attach_health(node, deadline_ms: float | None = None, topic: str = "/safety/health") -> HealthReporter:
    import yaml
    from hybrid_av_msgs.msg import NodeHealth

    name = node.get_name()
    if deadline_ms is None:
        deadline_ms = float(yaml.safe_load(DEADLINES.read_text())[name])
    pub = node.create_publisher(NodeHealth, topic, 10)

    def emit(stamp, node_name, period_ms, compute_ms, misses):
        m = NodeHealth()
        m.header.stamp = stamp
        m.node, m.period_ms, m.compute_ms, m.deadline_misses = node_name, period_ms, compute_ms, misses
        pub.publish(m)

    return HealthReporter(name, deadline_ms, emit)
