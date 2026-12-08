"""Stamp-to-tick mapping around the pure Watchdog (rclpy-free, host-testable)."""

from collections.abc import Sequence

from hybrid_av.safety.sensor_checks import FrozenDetector, StaleDetector
from hybrid_av.safety.watchdog import NodeSpec, Watchdog


class WatchdogCore:
    def __init__(
        self,
        specs: Sequence[NodeSpec],
        dt: float = 0.05,
        sensors: dict[str, int] | None = None,
        watch: Sequence[str] | None = None,
    ) -> None:
        """watch: the nodes this launch started (None: every row); other rows are ignored, unknown names raise."""
        if watch is not None:
            if bad := [w for w in watch if not w.isidentifier()]:
                raise ValueError(f"watch names must be plain identifiers: {bad}")
            if unknown := set(watch) - {s.node for s in specs}:
                raise ValueError(f"watch names without a watchdog.yaml row: {sorted(unknown)}")
            specs = [s for s in specs if s.node in watch]
        self.dog, self.dt, self._tick = Watchdog(specs), dt, None
        self._known = {s.node for s in specs}
        self.stale_det, self.frozen_det, self._arrived = StaleDetector(sensors or {}), FrozenDetector(), set()
        self.stale: frozenset[str] = frozenset()
        self.frozen: set[str] = set()

    def _of(self, stamp_s: float) -> int:
        return round(stamp_s / self.dt)

    def on_clock(self, stamp_s: float) -> None:
        """/clock is published first within a tick, so a new tick releases the previous one."""
        tick = self._of(stamp_s)
        if self._tick is not None and tick > self._tick:
            self.dog.on_tick_released(tick - 1)
            self.stale, self._arrived = self.stale_det.update(tick - 1, self._arrived), set()
        self._tick = tick if self._tick is None else max(self._tick, tick)

    def on_frame(self, sensor: str, h: bytes, ego_speed: float) -> None:
        """Frozen check on a content hash; the gate and the repeat count live in FrozenDetector."""
        (self.frozen.add if self.frozen_det.update(sensor, h, ego_speed) else self.frozen.discard)(sensor)

    def on_report(self, node: str, stamp_s: float, compute_ms: float, deadline_misses: int) -> None:
        if node in self.stale_det.period:  # plain sensor heartbeat
            self._arrived.add(node)
        if node in self._known:  # own table rows share the topic
            self.dog.on_output(node, self._of(stamp_s))
            self.dog.on_health(node, compute_ms, deadline_misses)

    def states(self):
        return self.dog.states()
