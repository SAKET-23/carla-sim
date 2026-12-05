"""X8 A2: final benchmark matrix spec and resumable runner (one JSON per episode; Plan X8 Task A2)."""

import json
import math
import os
from collections.abc import Callable, Mapping
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal

import numpy as np
import yaml

from hybrid_av.eval import seeds as _seeds
from hybrid_av.eval.collisions import at_fault
from hybrid_av.eval.metrics import ood_failed
from hybrid_av.eval.runner import run_episode
from hybrid_av.mpc.controller import MPCConfig
from hybrid_av.planning.reference import ReferenceConfig
from hybrid_av.rl.expert import ConstantAction
from hybrid_av.scenarios import make_scenario
from hybrid_av.scenarios.pass_rules import PASS_RULES, rule_input
from hybrid_av.sim.litesim.sim import LiteSim
from hybrid_av.stack import AutonomyStack
from hybrid_av.vehicle.actuation import LongitudinalMap
from hybrid_av.vehicle.params import VehicleParams

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MATRIX = ROOT / "configs/eval/final_matrix.yaml"
HELDOUT_MIN = getattr(_seeds, "HELDOUT_MIN", 100_000)
HELDOUT_CONFIGS = (ROOT / "configs/eval/benchmark.yaml",)  # configs whose seed ranges are held-out by name
_COLLISIONS = (1, 2, 3)


class HeldoutSeedError(getattr(_seeds, "HeldoutSeedError", ValueError)):  # type: ignore[misc]
    pass


@dataclass(frozen=True)
class Cell:
    config: str
    variant: str = ""

    @property
    def label(self) -> str:
        return f"{self.config}/{self.variant}" if self.variant else self.config

    @property
    def dirname(self) -> str:
        return f"{self.config}_{self.variant}" if self.variant else self.config


def parse_cell(label: str) -> Cell:
    return Cell(*label.split("/")) if "/" in label else Cell(label)


@dataclass(frozen=True)
class FinalRow:
    config: str
    variant: str
    family: str
    seed: int
    backend: Literal["litesim", "carla"]
    obs_mode: Literal["ground_truth", "perception"]
    success: (
        bool  # the family's pass rule; nominal/wet_curve/merge_deadlock: not ood_failed (eval/metrics.py)
    )
    at_fault: int
    unavoidable: int
    driving_score: float
    route_completion: float
    km: float
    min_ttc: float
    duration_s: float
    crashed: bool
    git_tag: str


@dataclass(frozen=True)
class Block:
    cells: tuple[Cell, ...]
    families: tuple[str, ...]
    start: int
    n: int


@dataclass(frozen=True)
class MatrixSpec:
    cells: tuple[Cell, ...]
    families: tuple[str, ...]
    plan: dict[str, tuple[Block, ...]]
    pairs: dict[str, tuple[tuple[Cell, Cell], ...]]
    switches: dict[str, dict[str, str]]  # cell label -> resolved switches


def load_matrix(path: Path) -> MatrixSpec:
    y = yaml.safe_load(Path(path).read_text())
    cells = tuple(map(parse_cell, y["cells"]))
    fams = tuple(y["families"])
    plan = {
        b: tuple(
            Block(
                tuple(map(parse_cell, blk["cells"])),
                fams if blk["families"] == "all" else tuple(blk["families"]),
                *blk["seeds"],
            )
            for blk in blocks
        )
        for b, blocks in y["plan"].items()
    }
    pairs = {b: tuple((parse_cell(a), parse_cell(c)) for a, c in ps) for b, ps in y["pairs"].items()}
    sw = {c.label: {**y["configs"][c.config], **y["variants"].get(c.variant, {})} for c in cells}
    return MatrixSpec(cells, fams, plan, pairs, sw)


def plan_episodes(spec: MatrixSpec, backend: str) -> list[tuple[Cell, str, int]]:
    out = {
        (c, f, s)
        for b in spec.plan[backend]
        for c in b.cells
        for f in b.families
        for s in range(b.start, b.start + b.n)
    }
    return sorted(out, key=lambda e: (e[0].label, e[1], e[2]))


EpisodeFn = Callable[[Cell, str, int], FinalRow]


def refuse_heldout(seeds, *, reason: str = "") -> None:
    """Hard check used when no A1 guard exists: seeds >= 100000 or seeds of the held-out configs are refused."""
    named = set()
    for p in HELDOUT_CONFIGS:
        for s in yaml.safe_load(p.read_text())["scenarios"]:
            named.update(range(s["seeds"][0], s["seeds"][0] + s["seeds"][1]))
    bad = sorted(s for s in set(seeds) if s >= HELDOUT_MIN or s in named)
    if bad:
        raise HeldoutSeedError(f"held-out seeds refused ({bad[0]}..{bad[-1]}, {len(bad)}){reason}")


def _guard(seeds: list[int], *, final: bool, purpose: str) -> None:
    hook = getattr(_seeds, "guard_seeds", None)
    if hook is not None:
        hook(seeds, heldout_ok=True, final=final, purpose=purpose)
        return
    # INTEGRATION POINT X8 A1: seeds.guard_seeds (freeze tag check + use ledger) is not merged; refuse until it is.
    if final:
        raise HeldoutSeedError("final run needs the X8 A1 guard (hybrid_av.eval.seeds.guard_seeds)")
    refuse_heldout(seeds, reason="; the X8 A1 guard is not available")


def _path(out: Path, cell: Cell, family: str, seed: int) -> Path:
    return out / "episodes" / cell.dirname / family / f"{seed}.json"


def _load(p: Path) -> FinalRow:
    return FinalRow(**json.loads(p.read_text()))


def _crashed(cell: Cell, family: str, seed: int, backend: str) -> FinalRow:
    nan = math.nan
    mode = "ground_truth" if _switch(cell, "objects") == "ground_truth" else "perception"
    return FinalRow(cell.config, cell.variant, family, seed, backend, mode, False, 0, 0, nan, nan, nan, nan, nan, True, _tag())  # fmt: skip


def _attempt(args: tuple) -> FinalRow:
    fn, cell, family, seed, backend, retries = args
    for k in range(retries + 1):
        try:
            return fn(cell, family, seed)
        except NotImplementedError:
            raise  # a config error (switch not implemented), not an episode crash
        except Exception:  # noqa: BLE001 - any episode failure is retried, then recorded as crashed
            if k == retries:
                return _crashed(cell, family, seed, backend)
    raise AssertionError("unreachable")


def run_matrix(
    spec: MatrixSpec,
    backend: str,
    out_dir: Path,
    episode_fn: EpisodeFn,
    workers: int = 1,
    *,
    final: bool,
    retries: int = 1,
) -> list[FinalRow]:
    """Writes `<out>/episodes/<config>[_<variant>]/<family>/<seed>.json`, skipping files that exist."""
    out, plan = Path(out_dir), plan_episodes(spec, backend)
    _guard([s for _, _, s in plan], final=final, purpose="x8 " + backend)
    todo = [e for e in plan if not _path(out, *e).exists()]
    jobs = [(episode_fn, *e, backend, retries) for e in todo]
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            results = pool.map(_attempt, jobs)
            _store(out, todo, results)
    else:
        _store(out, todo, map(_attempt, jobs))
    return [_load(_path(out, *e)) for e in plan]


def _store(out: Path, todo: list, results) -> None:
    for e, row in zip(todo, results, strict=True):
        p = _path(out, *e)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(row)))
        os.replace(tmp, p)


def _tag() -> str:
    try:
        return json.loads((ROOT / "results/FREEZE.json").read_text())["tag"]
    except (OSError, KeyError, ValueError):
        return ""


@lru_cache(maxsize=1)
def _default_spec() -> MatrixSpec:
    return load_matrix(DEFAULT_MATRIX)


def _switch(cell: Cell, key: str) -> str:
    return _default_spec().switches[cell.label][key]


def build_stack(switches: Mapping[str, str], params, lm) -> AutonomyStack:
    """Planner switch only: the controller (X6 nmpc) and tracker switches are not in AutonomyStack yet."""
    if switches["controller"] != "ltv":
        raise NotImplementedError(
            f"controller {switches['controller']!r}: AutonomyStack has no controller switch"
        )
    if switches["objects"] != "ground_truth":
        raise NotImplementedError("perception inputs need the CARLA backend")
    return AutonomyStack(params, lm, MPCConfig(), ReferenceConfig(), planner=switches["planner"])


def _source(policy: str):
    if policy == "neutral":
        return ConstantAction()
    from hybrid_av.policy.io import load_policy
    from hybrid_av.policy.network import TorchPolicySource

    models = json.loads((ROOT / "results/FREEZE.json").read_text())["models"]  # A4 writes it
    return TorchPolicySource(
        load_policy(Path(models["base_policy" if policy == "base" else policy]["path"]))[0]
    )


def _success(family: str, scn, res) -> bool:
    if family in PASS_RULES and family not in ("sensor_failure", "gnss_denied_tunnel", "night_fog"):
        return bool(PASS_RULES[family](rule_input(scn, res)))
    # shortcut: the three supervisor-log families (S2, S6, S10 rules) fall back to ood_failed, upgrade with X7 logs
    return not ood_failed(res, family)


def litesim_episode(cell: Cell, family: str, seed: int) -> FinalRow:
    sw = _default_spec().switches[cell.label]
    params, lm = VehicleParams(), LongitudinalMap()
    scn, sim, stack, src = (
        make_scenario(family, seed),
        LiteSim(params, lm),
        build_stack(sw, params, lm),
        _source(sw["policy"]),
    )
    if sw["supervisor"] == "off":
        res = run_episode(sim, scn, stack, src)
    else:
        from hybrid_av.eval.supervised import run_supervised_episode
        from hybrid_av.safety.odd import OddMonitor
        from hybrid_av.safety.supervisor import Supervisor
        from hybrid_av.sim.scripted_driver import ScriptedDriver

        cfg = yaml.safe_load((ROOT / "configs/safety/supervisor.yaml").read_text())
        sup = Supervisor(sw["supervisor"], {**cfg, "planner": sw["planner"]}, cfg["tor_s"])
        odd = OddMonitor(yaml.safe_load((ROOT / "configs/safety/odd.yaml").read_text()))
        res = run_supervised_episode(sim, scn, stack, src, sup, ScriptedDriver(None), odd).episode
    tr = res.trace
    collided = bool(np.isin(tr["infraction"], _COLLISIONS).any())
    ids = sorted(int(k[3:-2]) for k in tr if k.startswith("act") and k.endswith("_x"))
    af = sum(at_fault(tr, i) for i in ids) if collided else 0
    return FinalRow(
        cell.config, cell.variant, family, seed, "litesim", "ground_truth", _success(family, scn, res),
        af, int(collided and af == 0), res.driving_score, res.route_completion,
        float(tr["route_s"][-1]) / 1000.0, res.min_ttc, res.duration, False, _tag(),
    )  # fmt: skip
