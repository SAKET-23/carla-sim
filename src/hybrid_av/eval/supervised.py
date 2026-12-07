"""Supervised LiteSim episode (X7 A7): ODD monitor + L3/L4 supervisor stepped every second tick around run_episode."""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from hybrid_av.eval.runner import EpisodeResult, run_episode
from hybrid_av.rl.expert import ActionSource
from hybrid_av.safety.aeb import AebConfig, AebState, aeb, objects_from_ground_truth, objects_from_route
from hybrid_av.safety.odd import OddInputs, OddMonitor
from hybrid_av.safety.supervisor import MRM_STATES, Supervisor, SupervisorOutput, fault_names
from hybrid_av.sim.base import Scenario, Sim
from hybrid_av.sim.faults import FaultEvent, active_node_faults, apply_faults
from hybrid_av.sim.scripted_driver import ScriptedDriver
from hybrid_av.stack import AutonomyStack
from hybrid_av.types import ActuatorCommand

SUP_PERIOD = 2  # ticks: 10 Hz at the 20 Hz loop
END_AFTER = {"STOPPED": 40, "MANUAL": 20}  # ticks run past a terminal state, then the episode is closed
LOC_SIGMA = 0.1  # m, LiteSim localisation stand-in (ground-truth pose)


@dataclass
class SupervisedResult:
    episode: EpisodeResult
    states: list[SupervisorOutput]  # one per 10 Hz step, entry i at t = 0.1 i
    handover_ok: bool | None  # None: no takeover
    stop_distance: float | None  # m travelled from the MRM start to standstill; None: no MRM or not stopped
    peak_decel: float  # m/s2, largest measured deceleration from the MRM start (0 without MRM)
    lateral_offset: float | None  # m, largest |cross-track| from the MRM start; None without MRM


_LEVEL = {
    "NOMINAL": 0,
    "DEGRADED": 1,
    "TOR": 2,
    "MANUAL": 2,
    "MRM": 3,
    "MRM_IMMEDIATE": 3,
    "STOPPED": 3,
}  # StackOutput.level


def jerk_aware_stop_distance(
    v0: float, a: float, jerk: float = 3.0, tau: float = 0.2, dt: float = 0.001
) -> float:
    """Stop distance of a deceleration ramped from 0 at `jerk` to `a`, tapered at jerk/2 near v = 0 (X6
    controlled_stop), through a first-order plant lag `tau`: the ideal the 1.10 stop-distance bar is measured against
    (D4: v^2/(2a) conflicts with the jerk bar by construction)."""
    v = x = cmd = act = 0.0
    v = v0
    while v > 0:
        cmd = min(cmd + jerk * dt, a, float(np.sqrt(jerk * v)))
        act += (cmd - act) * dt / tau
        v -= act * dt
        x += max(v, 0.0) * dt
    return x


def handover_ok(lat_err: float, speed: float, limit: float, collided: bool, min_ttc: float) -> bool:
    return lat_err < 1.0 and speed <= limit and not collided and min_ttc > 2.0


def _min_ttc(obs) -> float:
    e, best = obs.ego, np.inf
    ev = np.array([e.vx * np.cos(e.psi) - e.vy * np.sin(e.psi), e.vx * np.sin(e.psi) + e.vy * np.cos(e.psi)])
    for o in obs.objects:
        p, v = np.array([o.x - e.x, o.y - e.y]), np.array([o.vx, o.vy]) - ev
        d = float(np.hypot(*p))
        closing = -float(p @ v) / max(d, 1e-6)
        if closing > 0:
            best = min(best, d / closing)
    return best


class _Supervised:
    """The stack run_episode sees: same API, but `act` steps the supervisor and passes its output on."""

    def __init__(self, stack, supervisor, driver, monitor, events, dead_nodes_fn, scenario: Scenario) -> None:
        self.stack, self.sup, self.driver, self.monitor = stack, supervisor, driver, monitor
        self.events, self.dead_nodes_fn, self.scn = events, dead_nodes_fn, scenario
        self.cfg = {**monitor.cfg, **supervisor.cfg}  # fault_names reads cam_conf_min / sat_max
        self.k, self.out, self.log, self.handover = 0, None, [], None
        self.end_tick: int | None = None
        self.aeb_cfg, self.aeb_state = AebConfig(), AebState()

    def __getattr__(self, name):
        return getattr(self.stack, name)

    def act(self, obs, action, features=None):
        feats = features or self.stack.features(obs)
        if self.k % SUP_PERIOD == 0:
            self._step(obs, action, feats)
        self.k += 1
        if self.out.state in END_AFTER and self.end_tick is None:
            self.end_tick = self.k + END_AFTER[self.out.state]
        out = self.stack.act(obs, action, feats, sup=self.out, mu_odd=obs.friction_true)
        p = self.stack.params
        route = getattr(
            self.stack, "route", None
        )  # D2: route path (delta 0); the arc only when no route exists
        if route is not None:
            objs, delta = objects_from_route(obs.ego, obs.objects, route, out.features.route_s), 0.0
        else:
            objs, delta = objects_from_ground_truth(obs.ego, obs.objects, self.aeb_cfg), out.control.delta
        engaged, brake, self.aeb_state = aeb(
            objs, obs.ego.vx, out.features.mu_est, self.aeb_state, self.aeb_cfg, delta, p.L, p.width, self.stack.lm,
        )  # fmt: skip
        if engaged:  # brake only, above whatever the MRM asks for
            out = dataclasses.replace(
                out, command=ActuatorCommand(out.command.steer, 0.0, max(out.command.brake, brake))
            )
        self.log[-1]["aeb"] = self.log[-1]["aeb"] or engaged
        out = dataclasses.replace(
            out, level=_LEVEL.get(self.out.state, 3), aeb=out.aeb or engaged
        )  # for the evidence recorder
        if engaged and self.out.mrm_variant == "pull_over":  # "unless needed": braking wins
            self.sup.abort_pull_over()
            self.out = dataclasses.replace(self.out, mrm_variant="in_lane_stop")
        return out

    def _step(self, obs, action, feats) -> None:
        e, t = obs.ego, obs.ego.t
        x = OddInputs(
            t, obs.friction_true, obs.context.speed_limit, True, None, None, True, True, LOC_SIGMA, None,
            dict.fromkeys(("camera", "lidar", "radar", "imu", "gnss"), True), 0, 0,
        )  # fmt: skip
        x = apply_faults(x, self.events, t)
        odd = self.monitor.update(x)
        dead = self.dead_nodes_fn(t) if self.dead_nodes_fn else active_node_faults(self.events, t)
        faults = fault_names(x, dead, self.cfg)
        before = self.sup.state
        out = self.sup.step(t, odd, faults, self.driver.takeover(t, self.sup.tor_start_t), e, None)
        if out.state == "MANUAL" and before != "MANUAL":
            self.handover = handover_ok(
                abs(feats.lateral), e.vx, obs.context.speed_limit, False, _min_ttc(obs)
            )  # an episode stops at a collision, so none has happened yet
        self.out = out
        b = getattr(self.stack, "behavior", None)
        self.log.append({**dataclasses.asdict(out), "behavior": b.state if b else "-", "aeb": False})


class _Ending:
    """Sim wrapper: closes the episode (as `timeout`) when the supervised stack asks for it."""

    def __init__(self, sim: Sim, sv: _Supervised) -> None:
        self.sim, self.sv, self.n = sim, sv, 0

    def __getattr__(self, name):
        return getattr(self.sim, name)

    def step(self, cmd):
        obs, info = self.sim.step(cmd)
        self.n += 1
        if self.sv.end_tick is not None and self.n >= self.sv.end_tick:
            info = dataclasses.replace(info, timeout=True)
        return obs, info


def run_supervised_episode(
    sim: Sim,
    scenario: Scenario,
    stack: AutonomyStack,
    source: ActionSource,
    supervisor: Supervisor,
    driver: ScriptedDriver,
    monitor: OddMonitor,
    *,
    faults: tuple[FaultEvent, ...] = (),
    dead_nodes_fn: Callable[[float], frozenset[str]] | None = None,
    log_path: Path | None = None,
    on_tick=None,
) -> SupervisedResult:
    """Fault events: `faults` plus `scenario.faults`. Ends at the route end, a collision, the time limit, or shortly
    after STOPPED or MANUAL (that closing is not counted as a timeout or deadlock). `.log` rows are the A10 HUD's
    JSON lines (SupervisorOutput fields, `behavior`, `aeb`), written to `log_path` when given."""
    sv = _Supervised(stack, supervisor, driver, monitor, (*faults, *scenario.faults), dead_nodes_fn, scenario)
    ep = run_episode(_Ending(sim, sv), scenario, sv, source, on_tick=on_tick)  # type: ignore[arg-type]
    if sv.end_tick is not None and ep.duration < scenario.time_limit - 1e-6:
        ep.infractions["timeout"], ep.deadlock = 0, False
    if log_path:
        log_path.write_text("\n".join(json.dumps(r) for r in sv.log))
    tr = ep.trace
    i0 = next((2 * i for i, o in enumerate(sv.log) if o["state"] in MRM_STATES), None)
    stop = lat = None
    peak = 0.0
    if i0 is not None:
        x, y, vx = tr["x"][i0:], tr["y"][i0:], tr["vx"][i0:]
        if vx[-1] < 0.1:
            stop = float(np.sum(np.hypot(np.diff(x), np.diff(y))))
        peak = float(max(0.0, -np.min(np.diff(vx) / sim.dt))) if len(vx) > 1 else 0.0
        lat = float(np.max(np.abs(tr["cross_track"][i0:])))
    states = [SupervisorOutput(**{f: r[f] for f in SupervisorOutput.__dataclass_fields__}) for r in sv.log]
    return SupervisedResult(ep, states, sv.handover, stop, peak, lat)
