"""X7 E-12: attach ScenarioRunner v0.9.16 (external process, --waitForEgo, no --sync) and log who ticks the world.

  python scripts/scenario_runner_attach.py --scenarios-dir DIR --out DIR     (pod only; needs CARLA and SCENARIO_RUNNER_ROOT)
Verdict "keep" = 0 foreign ticks and no frame gap after the episode start; otherwise "reject". Nothing of
ScenarioRunner is vendored or imported: it is launched with subprocess.
"""

import argparse
import inspect
import json
import os
import subprocess
import sys
import time
from itertools import pairwise
from pathlib import Path


class TickLog:
    """Wraps world.tick: records the calling `file:function` and the returned frame for every tick."""

    def __init__(self, world) -> None:
        self.entries: list[dict] = []
        self._tick = world.tick
        world.tick = self._wrapped

    def _wrapped(self, *a, **k):
        c = inspect.stack()[1]
        frame = self._tick(*a, **k)
        self.entries.append({"caller": f"{Path(c.filename).name}:{c.function}", "frame": frame})
        return frame


def verdict(entries: list[dict], start_frame: int, owner: str) -> str:
    after = sorted((e for e in entries if e["frame"] >= start_frame), key=lambda e: e["frame"])
    foreign = [e for e in after if not e["caller"].endswith(f":{owner}")]
    gaps = any(b["frame"] - a["frame"] > 1 for a, b in pairwise(after))
    return "keep" if not foreign and not gaps else "reject"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scenarios-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--owner", default="tick", help="function name of our bridge's tick call")
    ap.add_argument("--timeout", type=float, default=600.0)
    a = ap.parse_args(argv)
    import carla  # pod only

    world = carla.Client("localhost", 2000).get_world()
    log, frames = TickLog(world), []
    world.on_tick(lambda snap: frames.append(snap.frame))
    sr = Path(os.environ["SCENARIO_RUNNER_ROOT"]) / "scenario_runner.py"
    procs = [
        subprocess.Popen([sys.executable, str(sr), "--openscenario", str(f), "--waitForEgo"])
        for f in sorted(a.scenarios_dir.glob("*.xosc"))
    ]
    t0 = time.time()
    while any(p.poll() is None for p in procs) and time.time() - t0 < a.timeout:
        time.sleep(0.5)
    for p in procs:
        p.terminate()
    start = frames[0] if frames else 0
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "ticks.json").write_text(json.dumps({"ticks": log.entries, "frames": frames}))
    v = verdict(log.entries, start, a.owner)
    (a.out / "verdict.txt").write_text(v + "\n")
    print(v)


if __name__ == "__main__":
    main()
