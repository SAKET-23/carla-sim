"""Stereo benchmark: SGBM in process, learned methods as subprocesses into /workspace/external/<name> (never imported).

stereo_benchmark.py --bag DIR --methods sgbm,ffs,raft --out results.json -> one table with ms_per_frame per method.
"""

import argparse
import json
import subprocess
import time
from pathlib import Path

LEARNED = {  # name -> (cwd, command); {bag} and {out} are filled in
    "ffs": (
        "/workspace/external/Fast-FoundationStereo",
        ["python", "run_bag.py", "--bag", "{bag}", "--out", "{out}"],
    ),
    "raft": ("/workspace/external/RAFT-Stereo", ["python", "run_bag.py", "--bag", "{bag}", "--out", "{out}"]),
}


def run_learned(name: str, bag: str, out: Path) -> dict:
    cwd, cmd = LEARNED[name]
    sub = out.with_suffix(f".{name}.json")
    t0 = time.perf_counter()
    r = subprocess.run(
        [c.format(bag=bag, out=sub) for c in cmd], cwd=cwd, capture_output=True, text=True, check=False
    )
    row = {"returncode": r.returncode, "wall_s": time.perf_counter() - t0}
    if r.returncode == 0 and sub.exists():
        row.update(json.loads(sub.read_text()))
    return row


def main(argv=None, reader=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bag", required=True)
    ap.add_argument("--methods", default="sgbm,ffs,raft")
    ap.add_argument("--range-bins", default="0,10,20,40,60")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    res = {}
    for m in a.methods.split(","):
        if m == "sgbm":
            import eval_stereo  # sibling script, imported lazily so --help stays light

            res[m] = eval_stereo.evaluate(
                reader() if reader else eval_stereo.read_bag(a.bag),
                [float(x) for x in a.range_bins.split(",")], 640.0, 0.54,
            )  # fmt: skip
            res[m]["ms_per_frame"] = res[m]["cpu_ms_per_frame"]
        else:
            res[m] = run_learned(m, a.bag, a.out)
            res[m]["ms_per_frame"] = res[m].get("ms_per_frame")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    main()
