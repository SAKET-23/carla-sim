"""Fault detection delay from a supervisor log (X7 A8, K-4)."""

import math
from collections.abc import Sequence

from hybrid_av.safety.supervisor import SupervisorOutput
from hybrid_av.sim.faults import FaultEvent, cause_token


def detection_delay(
    log: Sequence[SupervisorOutput], events: tuple[FaultEvent, ...], dt: float = 0.1
) -> dict[str, float]:
    """Seconds from t_start to the first log entry (entry i is at t = i * dt, the 10 Hz step) whose cause names the fault."""
    out = {}
    for e in events:
        tok = cause_token(e)
        hit = next(
            (i * dt for i, o in enumerate(log) if i * dt >= e.t_start and tok in o.cause.split(",")), None
        )
        out[f"{e.target}:{e.kind}"] = math.inf if hit is None else hit - e.t_start
    return out
