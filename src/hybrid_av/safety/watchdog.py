"""Tick-based node watchdog (02-architecture.md section 5). Pure; wall-clock silence is never an input."""

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml

State = Literal["OK", "DEGRADED", "DEAD"]
_WINDOW, _SLOW_REPORTS, _DEAD_MISSES = 10, 3, 3
STARTUP_GRACE_TICKS = (
    100  # 5 s at 20 Hz: the spec gives none; covers model-loading nodes (segmentation, detection)
)


@dataclass(frozen=True)
class NodeSpec:
    node: str
    topic: str
    period_ticks: int
    deadline_ms: float
    critical: bool


def load_specs(path: str | Path) -> list[NodeSpec]:
    return [NodeSpec(**row) for row in yaml.safe_load(Path(path).read_text())["nodes"]]


class _Node:
    def __init__(self, spec: NodeSpec) -> None:
        self.spec, self.last_output, self.missed = spec, None, 0
        self.slow: deque[bool] = deque(maxlen=_WINDOW)


class Watchdog:
    def __init__(self, specs: Sequence[NodeSpec], startup_grace_ticks: int = STARTUP_GRACE_TICKS) -> None:
        self._nodes = {s.node: _Node(s) for s in specs}
        self._grace, self._first = startup_grace_ticks, None

    def on_output(self, node: str, tick: int) -> None:
        n = self._nodes[node]
        n.last_output = tick if n.last_output is None else max(n.last_output, tick)
        n.missed = 0

    def on_health(self, node: str, compute_ms: float, deadline_misses: int) -> None:
        n = self._nodes[
            node
        ]  # spec: compute_ms > deadline in 3 of the last 10 reports; deadline_misses (cumulative) is unused
        n.slow.append(compute_ms > n.spec.deadline_ms)

    def on_tick_released(self, tick: int) -> None:
        self._first = tick if self._first is None else self._first
        for n in self._nodes.values():
            if n.last_output is None:  # never reported: DEAD once the startup grace has passed
                n.missed = _DEAD_MISSES if tick - self._first >= self._grace else 0
            elif tick % n.spec.period_ticks == 0 and n.last_output < tick:
                n.missed += 1

    def states(self) -> dict[str, State]:
        def state(n: _Node) -> State:
            if n.missed >= _DEAD_MISSES:
                return "DEAD"
            return "DEGRADED" if n.missed or sum(n.slow) >= _SLOW_REPORTS else "OK"

        return {k: state(n) for k, n in self._nodes.items()}
