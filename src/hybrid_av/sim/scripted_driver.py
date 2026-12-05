"""Scripted human driver: takes over a fixed time after the TOR started, or never (topic §4.5)."""

from __future__ import annotations


class ScriptedDriver:
    def __init__(self, reaction_s: float | None) -> None:
        self.reaction_s = reaction_s

    def takeover(self, t: float, tor_start_t: float | None) -> bool:
        if self.reaction_s is None or tor_start_t is None:
            return False
        return t - tor_start_t >= self.reaction_s - 1e-9  # tolerance: t is a sum of 0.1 s steps
