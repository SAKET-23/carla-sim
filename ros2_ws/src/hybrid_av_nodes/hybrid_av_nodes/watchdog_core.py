"""Stamp-to-tick mapping around the pure Watchdog (rclpy-free, host-testable)."""

from collections.abc import Sequence

from hybrid_av.safety.watchdog import NodeSpec, Watchdog


class WatchdogCore:
    def __init__(self, specs: Sequence[NodeSpec], dt: float = 0.05) -> None:
        self.dog, self.dt, self._tick = Watchdog(specs), dt, None
        self._known = {s.node for s in specs}

    def _of(self, stamp_s: float) -> int:
        return round(stamp_s / self.dt)

    def on_clock(self, stamp_s: float) -> None:
        """/clock is published first within a tick, so a new tick releases the previous one."""
        tick = self._of(stamp_s)
        if self._tick is not None and tick > self._tick:
            self.dog.on_tick_released(tick - 1)
        self._tick = tick if self._tick is None else max(self._tick, tick)

    def on_report(self, node: str, stamp_s: float, compute_ms: float, deadline_misses: int) -> None:
        if node in self._known:  # own table rows share the topic
            self.dog.on_output(node, self._of(stamp_s))
            self.dog.on_health(node, compute_ms, deadline_misses)

    def states(self):
        return self.dog.states()
