"""LiteSim scripted actors; parameter keys in Plan/02-system-design/scenarios.md section 4."""

import copy
import math

import numpy as np

from hybrid_av.planning.route import Route
from hybrid_av.sim.base import Scenario, ScriptedActor
from hybrid_av.sim.litesim.idm import IdmParams, idm_step
from hybrid_av.sim.litesim.lanes import LaneSet
from hybrid_av.sim.litesim.rules import ego_box_offset
from hybrid_av.sim.triggers import fired
from hybrid_av.types import EgoState, ObjectState
from hybrid_av.vehicle.params import VehicleParams

_SPAWN_DIST = 80.0  # m before / after the conflict point
_LANE_GAP = 3.5  # m between the two lanes of a bidirectional stream
_CAR = (4.5, 1.9, 1.5)  # length, width, height
_PED = (0.5, 0.5, 1.7)
_PED_MARGIN = 2.0  # m beyond the lane edge where the pedestrian waits


class ActorManager:
    def __init__(self, scenario: Scenario, route: Route, rng: np.random.Generator) -> None:
        self.sc, self.route = scenario, route
        self.lanes = LaneSet(route, *scenario.lanes)
        self._scripted = [a for a in scenario.actors if a.script]
        self._ego_p = VehicleParams()  # shortcut: default ego box, upgrade if the sim gets other params
        self._rng0 = copy.deepcopy(rng)
        self.reset()

    def _pose(self, s: float, lateral: float) -> tuple[float, float, float, float, float]:
        """World (x, y), route heading and left normal (nx, ny) at s, offset by `lateral`."""
        on = min(max(s, 0.0), self.route.length)
        d = self.route.sample(np.array([on]))
        psi = float(d["psi"][0])
        nx, ny = -math.sin(psi), math.cos(psi)
        over = s - on  # past either route end: continue straight, do not park on it (behind the start: s < 0)
        x, y = float(d["x"][0]) + over * math.cos(psi), float(d["y"][0]) + over * math.sin(psi)
        return x + lateral * nx, y + lateral * ny, psi, nx, ny

    def _streams(self, a: ScriptedActor) -> list[tuple[int, float]]:
        """(direction, route s of the lane) per lane; direction +1 moves along the left normal."""
        p = a.params
        s_c = self.sc.junction_s[int(p["junction_index"])][0] + p["path_offset"]
        d = int(p["direction"])
        # shortcut: lane layout for direction 0 (+1 lane behind, -1 lane ahead) is not in the docs
        return [(1, s_c - _LANE_GAP / 2), (-1, s_c + _LANE_GAP / 2)] if d == 0 else [(d, s_c)]

    def reset(self) -> None:
        self._rng = copy.deepcopy(self._rng0)
        self._lead = {}  # actor id -> [s, v, brake_started]
        self._ped = {}  # actor id -> [triggered, lateral]
        self._idm = {}  # actor id -> [s, v]
        self._cmd = {}  # lead id -> (target speed, rate) set by a script step
        self._walk_speed = {}  # pedestrian id -> speed set by a "walk" step
        self._fired = set()  # (actor id, step index) of script steps already run
        self._onc = {}  # oncoming_stream id -> dict(next, spawns, n)
        self._cut = {}  # actor id -> s
        self._cut_t = {}  # cut_in id -> blend start time set by a "cut_in" step
        self._cross = []  # per lane: dict(actor, dir, s, speed, next_spawn, spawns [(t, n)], n)
        for a in self.sc.actors:
            if a.kind == "lead":
                self._lead[a.id] = [a.params["s0"], a.params["v_cruise"]]
            elif a.kind == "idm_vehicle":
                self._idm[a.id] = [a.params["s0"], a.params["v0"] * self._rng.uniform(0.9, 1.0)]
            elif a.kind == "cut_in":
                self._cut[a.id] = a.params["s0"]
            elif a.kind == "pedestrian_crossing":
                lw = float(self.route.sample(np.array([a.params["s"]]))["lane_width"][0])
                self._ped[a.id] = [False, a.params["side"] * (lw / 2 + _PED_MARGIN)]
            elif a.kind == "oncoming_stream":  # pre-rolled so the stream is already flowing at t = 0
                self._onc[a.id] = {
                    "next": -a.params["s"] / a.params["speed"] + self._gap(a),
                    "spawns": [],
                    "n": 0,
                }
            elif a.kind == "cross_stream":
                for d, s in self._streams(a):
                    lane = {"actor": a, "dir": d, "s": s, "spawns": [], "n": 0}
                    # pre-roll so the stream is already flowing at t = 0
                    lane["next"] = self._next_spawn(a, -2 * _SPAWN_DIST / a.params["speed"])
                    self._cross.append(lane)

    def _gap(self, a: ScriptedActor, rng: np.random.Generator | None = None) -> float:
        p = a.params
        return p["gap_min"] + (rng or self._rng).exponential(p["gap_mean"] - p["gap_min"])

    def _next_spawn(self, a: ScriptedActor, t: float) -> float:
        """Spawn time after t. `hole` = (t, width): no car reaches the conflict point from t to t + width (s), so the
        stream is guaranteed one gap of that width; a spawn that would fall inside it moves to its end."""
        nxt = t + self._gap(a)
        if "hole" in a.params:
            lo = a.params["hole"][0] - _SPAWN_DIST / a.params["speed"]  # arrival time -> spawn time
            nxt = lo + a.params["hole"][1] if lo < nxt < lo + a.params["hole"][1] else nxt
        return nxt

    def sample_gaps(self, stream_index: int, n: int) -> np.ndarray:
        """Next n headways of a stream, from a separate generator (simulation unaffected)."""
        a = self._cross[stream_index]["actor"]
        rng = np.random.default_rng([self.sc.seed, 1, stream_index])
        return np.array([self._gap(a, rng) for _ in range(n)])

    def _conflict_s(self, a: ScriptedActor) -> float:
        if a.kind == "lead":
            return self._lead[a.id][0]
        if a.kind == "idm_vehicle":
            return self._idm[a.id][0]
        if a.kind == "cut_in":
            return self._cut[a.id]
        if a.kind == "cross_stream":
            return self.sc.junction_s[int(a.params["junction_index"])][0] + a.params["path_offset"]
        return a.params["s"]

    def _run_scripts(self, t: float, ego: EgoState, ego_s: float) -> None:
        if not self._scripted:
            return
        conflict = {a.id: self._conflict_s(a) for a in self.sc.actors}
        for a in self._scripted:
            for i, step in enumerate(a.script):
                if (a.id, i) not in self._fired and fired(step.when, t, ego_s, ego.vx, conflict):
                    self._fired.add((a.id, i))  # a step runs once
                    self._apply(a, step.action, step.params, t)

    def _apply(self, a: ScriptedActor, action: str, q: dict[str, float], t: float) -> None:
        if a.kind == "pedestrian_crossing" and action == "walk":
            self._ped[a.id][0] = True
            if "speed" in q:
                self._walk_speed[a.id] = q["speed"]
        elif a.kind == "cut_in" and action == "cut_in":
            self._cut_t[a.id] = t
        elif a.kind == "lead" and action in ("brake", "stop", "go", "set_speed"):
            self._cmd[a.id] = {
                "brake": (q.get("to", 0.0), q.get("decel", 4.0)),
                "stop": (0.0, q.get("decel", 4.0)),
                "go": (a.params["v_cruise"], q.get("accel", 1.5)),
                "set_speed": (q.get("v", 0.0), q.get("rate", 2.0)),
            }[action]
        else:
            raise ValueError(f"script action {action!r} is not supported for actor kind {a.kind!r}")

    def step(self, t: float, dt: float, ego: EgoState, ego_s: float) -> tuple[ObjectState, ...]:
        """Actor states at time t + dt."""
        te, out = t + dt, []
        self._run_scripts(t, ego, ego_s)
        self._step_idm(dt, ego, ego_s)
        lanes = iter(self._cross)
        for a in self.sc.actors:
            p = a.params
            if a.kind == "lead":
                st = self._lead[a.id]
                if a.id in self._cmd:
                    tgt, rate = self._cmd[a.id]
                    st[1] += max(-rate * dt, min(rate * dt, tgt - st[1]))
                elif p["brake_t"] >= 0 and t >= p["brake_t"]:
                    t_hold = p["brake_t"] + (p["v_cruise"] - p["brake_to"]) / p["brake_decel"]
                    if t >= t_hold + p.get("brake_hold", math.inf):
                        st[1] = min(st[1] + p.get("recover_accel", 1.5) * dt, p["v_cruise"])
                    else:
                        st[1] = max(st[1] - p["brake_decel"] * dt, p["brake_to"])
                st[0] += st[1] * dt
                x, y, psi, _, _ = self._pose(st[0], 0.0)
                out.append(
                    self._obj(a.id, a.cls, x, y, psi, _CAR, st[1] * math.cos(psi), st[1] * math.sin(psi))
                )
            elif a.kind == "idm_vehicle":
                s, v = self._idm[a.id]
                lw = float(np.interp(s, self.route.s, self.route.lane_width))
                x, y, psi, _, _ = self._pose(s, int(p["lane"]) * lw)  # straight on past the route end
                out.append(
                    self._obj(
                        a.id,
                        a.cls,
                        x,
                        y,
                        psi,
                        (p["length"], _CAR[1], _CAR[2]),
                        v * math.cos(psi),
                        v * math.sin(psi),
                    )
                )
            elif a.kind == "cut_in":  # constant speed; lateral offset ramps from its lane to the route lane
                self._cut[a.id] += p["v"] * dt
                lw = float(np.interp(self._cut[a.id], self.route.s, self.route.lane_width))
                frac = min(max((te - self._cut_t.get(a.id, p["t_cut"])) / p["t_lc"], 0.0), 1.0)
                x, y, psi, nx, ny = self._pose(self._cut[a.id], p["lane"] * lw * (1.0 - frac))
                vl = (
                    -p["lane"] * lw / p["t_lc"] if 0.0 < frac < 1.0 else 0.0
                )  # lateral speed along the left normal
                out.append(
                    self._obj(
                        a.id,
                        a.cls,
                        x,
                        y,
                        psi,
                        _CAR,
                        p["v"] * math.cos(psi) + vl * nx,
                        p["v"] * math.sin(psi) + vl * ny,
                    )
                )
            elif a.kind == "pedestrian_crossing":
                st = self._ped[a.id]
                lw = float(self.route.sample(np.array([p["s"]]))["lane_width"][0])
                edge = lw / 2 + _PED_MARGIN
                st[0] = st[0] or p["s"] - ego_s <= p.get(
                    "trigger_dist", -math.inf
                )  # scripted: no distance trigger
                v, speed = 0.0, self._walk_speed.get(a.id, p["speed"])
                if st[0] and st[1] * p["side"] > -edge + 1e-12:
                    step = min(speed * dt, st[1] * p["side"] + edge)
                    st[1] -= p["side"] * step
                    v = speed
                x, y, psi, nx, ny = self._pose(p["s"], st[1])
                out.append(self._obj(a.id, a.cls, x, y, psi, _PED, -p["side"] * v * nx, -p["side"] * v * ny))
            elif a.kind in ("parked", "static_obstacle"):
                x, y, psi, _, _ = self._pose(p["s"], p["lateral"])
                out.append(self._obj(a.id, a.cls, x, y, psi, (p["length"], p["width"], _CAR[2]), 0.0, 0.0))
            elif a.kind == "cross_stream":
                for _ in self._streams(a):
                    out.extend(self._cross_lane(next(lanes), te))
            elif a.kind == "oncoming_stream":
                out.extend(self._oncoming(a, self._onc[a.id], te))
        return tuple(out)

    def _oncoming(self, a: ScriptedActor, lane: dict, te: float) -> list[ObjectState]:
        """Vehicles spawning at route s = params["s"] and driving back along the route at `lateral`."""
        p = a.params
        while lane["next"] <= te:
            lane["spawns"].append((lane["next"], lane["n"]))
            lane["n"] += 1
            lane["next"] += self._gap(a)
        lane["spawns"] = [
            (ts, n) for ts, n in lane["spawns"] if p["s"] - p["speed"] * (te - ts) >= -_SPAWN_DIST
        ]
        res = []
        for ts, n in lane["spawns"]:
            x, y, psi, _, _ = self._pose(p["s"] - p["speed"] * (te - ts), p["lateral"])
            vx, vy = -p["speed"] * math.cos(psi), -p["speed"] * math.sin(psi)
            res.append(self._obj(1000 * a.id + n, a.cls, x, y, psi + math.pi, _CAR, vx, vy))
        return res

    def _step_idm(self, dt: float, ego: EgoState, ego_s: float) -> None:
        """Advance IDM vehicles; leader = nearest object ahead in the same lane (all from the start-of-step state)."""
        if not self._idm:
            return
        objs = [
            (
                self.lanes.lane_of(ego.x, ego.y, ego_s),
                ego_s + ego_box_offset(self._ego_p),
                ego.vx,
                self._ego_p.length,
            )
        ]  # lane, s, v, length
        for a in self.sc.actors:
            p = a.params
            if a.kind == "lead":
                objs.append((0, *self._lead[a.id][:2], _CAR[0]))
            elif a.kind == "idm_vehicle":
                objs.append((int(p["lane"]), *self._idm[a.id], p["length"]))
            elif a.kind in ("parked", "static_obstacle"):
                x, y, _, _, _ = self._pose(p["s"], p["lateral"])
                objs.append((self.lanes.lane_of(x, y, p["s"]), p["s"], 0.0, p["length"]))
        new = {}
        for a in self.sc.actors:
            if a.kind != "idm_vehicle":
                continue
            s, v = self._idm[a.id]
            lane, length = int(a.params["lane"]), a.params["length"]
            ahead = [o for o in objs if o[0] == lane and o[1] > s]
            gap = v_l = None
            if ahead:
                o = min(ahead, key=lambda o: o[1])
                gap, v_l = o[1] - s - (o[3] + length) / 2, o[2]
            prm = IdmParams(v0=a.params["v0"])
            new[a.id] = list(idm_step(s, v, gap, v_l, dt, prm))
        self._idm.update(new)

    def _cross_lane(self, lane: dict, te: float) -> list[ObjectState]:
        a, v = lane["actor"], lane["actor"].params["speed"]
        while lane["next"] <= te:
            lane["spawns"].append((lane["next"], lane["n"]))
            lane["n"] += 1
            lane["next"] = self._next_spawn(a, lane["next"])
        lane["spawns"] = [(ts, n) for ts, n in lane["spawns"] if v * (te - ts) - _SPAWN_DIST <= _SPAWN_DIST]
        d, res = lane["dir"], []
        for ts, n in lane["spawns"]:
            u = v * (te - ts) - _SPAWN_DIST  # distance past the conflict point along the travel direction
            x, y, psi, nx, ny = self._pose(lane["s"], d * u)
            res.append(
                self._obj(
                    1000 * a.id + 2 * n + (d < 0),
                    a.cls,
                    x,
                    y,
                    psi + d * math.pi / 2,
                    _CAR,
                    d * v * nx,
                    d * v * ny,
                )
            )
        return res

    @staticmethod
    def _obj(id_, cls, x, y, yaw, dims, vx, vy) -> ObjectState:
        return ObjectState(id_, cls, x, y, dims[2] / 2, yaw, dims[0], dims[1], dims[2], vx, vy)
