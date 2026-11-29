"""Launch OpenPCDet tools/train.py or tools/test.py with unused datasets stubbed out.

Run with the pcdet venv's python, from the repo root (configs use cwd-relative paths):
  python scripts/train_pcdet.py --pcdet-root <OpenPCDet> [train|test] -- <tool args>
"""

import argparse
import runpy
import sys
import types
from pathlib import Path

# pcdet/datasets/__init__.py imports every dataset; these fail on the pod (missing deps,
# TorchScript errors) and we never use them. Add names here if others fail similarly.
STUBBED = (("argo2.argo2_dataset", "Argo2Dataset"),)


def install_stubs() -> None:
    for sub, cls_name in STUBBED:
        pkg, _, mod = sub.rpartition(".")
        base = f"pcdet.datasets.{pkg}"
        parent = types.ModuleType(base)
        parent.__path__ = []
        leaf = types.ModuleType(f"{base}.{mod}")

        def _init(self, *a, _n=cls_name, **k):
            raise RuntimeError(f"{_n} is stubbed out by train_pcdet.py")

        setattr(leaf, cls_name, type(cls_name, (), {"__init__": _init}))
        sys.modules[base] = parent
        sys.modules[leaf.__name__] = leaf


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pcdet-root", required=True, type=Path)
    ap.add_argument("tool", nargs="?", choices=("train", "test"), default="train")
    ap.add_argument("args", nargs=argparse.REMAINDER)
    ns = ap.parse_args()
    fwd = ns.args[1:] if ns.args[:1] == ["--"] else ns.args
    tools = ns.pcdet_root.resolve() / "tools"
    script = str(tools / f"{ns.tool}.py")
    install_stubs()
    sys.path.insert(0, str(tools))
    sys.argv = [script, *fwd]
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()
