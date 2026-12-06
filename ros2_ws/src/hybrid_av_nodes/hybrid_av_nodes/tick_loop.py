"""Tick ownership and the command deadline (architecture.md section 5). Pure core; reused by the CARLA bridge."""

import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Generic, TypeVar

from hybrid_av.types import ActuatorCommand

_STAMP_TOL = 1e-6
_BRAKE = ActuatorCommand(0.0, 0.0, 1.0)
T = TypeVar("T")


class StampMailbox(Generic[T]):
    """Thread-safe store of recent payloads (commands, policy actions) keyed by the stamp of the tick they answer."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._items: deque[tuple[float, T]] = deque(maxlen=16)

    def put(self, stamp: float, cmd: T) -> None:
        with self._cond:
            self._items.append((stamp, cmd))
            self._cond.notify_all()

    def wait_for(self, stamp: float, timeout: float) -> T | None:
        def find():
            return next((c for s, c in reversed(self._items) if abs(s - stamp) <= _STAMP_TOL), None)

        with self._cond:
            return self._cond.wait_for(find, timeout)


CommandMailbox = StampMailbox


@dataclass
class TickStats:
    ticks: int = 0
    late_commands: int = 0
    warmup_ticks: int = 0  # late commands during the first `warmup_ticks` ticks (ECC-21)
    step_ms: list[float] = field(default_factory=list)  # per tick: sim step, publish, command wait
    publish_ms: list[float] = field(default_factory=list)
    wait_ms: list[float] = field(default_factory=list)


class TickLoop:
    def __init__(
        self,
        step: Callable[[ActuatorCommand], tuple[float, bool]],
        publish: Callable[[float], None],
        mailbox: CommandMailbox,
        command_timeout: float = 1.0,
        warmup_ticks: int = 20,
        initial_command: ActuatorCommand = _BRAKE,
        late_stop_after: int = 0,  # 0 = off
        stop: Callable[[ActuatorCommand], ActuatorCommand] | None = None,
    ) -> None:
        self.step, self.publish, self.mailbox = step, publish, mailbox
        self.command_timeout, self.warmup, self.initial = command_timeout, warmup_ticks, initial_command
        self.late_stop_after, self.stop = late_stop_after, stop

    def run(self, max_ticks: int | None = None) -> TickStats:
        stats, last, streak = TickStats(), self.initial, 0
        while True:
            t0 = time.perf_counter()
            t, done = self.step(last)
            t1 = time.perf_counter()
            stats.ticks += 1
            self.publish(t)
            t2 = time.perf_counter()
            cmd = self.mailbox.wait_for(
                t, self.command_timeout
            )  # also after the final step: one command per tick
            t3 = time.perf_counter()
            stats.step_ms.append((t1 - t0) * 1e3)
            stats.publish_ms.append((t2 - t1) * 1e3)
            stats.wait_ms.append((t3 - t2) * 1e3)
            if cmd is None:
                if stats.ticks > self.warmup:
                    stats.late_commands += 1
                    streak += 1
                    if self.late_stop_after and self.stop and streak >= self.late_stop_after:
                        last = self.stop(
                            last
                        )  # applied next tick; the steering rate limit acts on the applied stop
                else:
                    stats.warmup_ticks += 1
            else:
                last, streak = cmd, 0
            if done or stats.ticks == max_ticks:
                return stats
