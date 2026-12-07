"""Gate the regenerated detection dataset on the per-split box counts of configs/perception/dataset_regen.yaml.

check_split_stats.py --stats split_stats.txt --config configs/perception/dataset_regen.yaml
Reads the `<split>: N frames  classes {...}` lines of the G3 tooling; exits 1 and lists every miss.
"""

import argparse
import ast
import re
import sys
from pathlib import Path

import yaml


def check_stats(stats_text: str, cfg: dict) -> list[str]:
    seen = {
        m[1]: ast.literal_eval(m[2])
        for m in re.finditer(r"^(\w+):\s*\d+ frames\s+classes (\{.*\})\s*$", stats_text, re.MULTILINE)
    }
    fails = []
    for split, need in cfg["targets"]["min_boxes"].items():
        for cls, n in need.items():
            have = seen.get(split, {}).get(cls, 0)
            if have < n:
                fails.append(f"{split} {cls}: {have} < {n}")
    return fails


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stats", type=Path, required=True)
    ap.add_argument("--config", type=Path, required=True)
    a = ap.parse_args(argv)
    fails = check_stats(a.stats.read_text(), yaml.safe_load(a.config.read_text()))
    print("\n".join(fails) if fails else "all targets met")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
