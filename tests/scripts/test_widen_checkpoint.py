import importlib.util
from pathlib import Path

import torch

from hybrid_av.perception.pillars import PillarConfig, PointPillarsNet, load_openpcdet_state_dict

ROOT = Path(__file__).resolve().parents[2]


def test_widen_checkpoint_cli(tmp_path):
    spec = importlib.util.spec_from_file_location("widen_checkpoint", ROOT / "scripts/widen_checkpoint.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    torch.save({"model_state": PointPillarsNet(PillarConfig()).state_dict()}, tmp_path / "a.pth")
    assert mod.main(["--src", str(tmp_path / "a.pth"), "--dst", str(tmp_path / "b.pth"), "--extra", "9"]) == 0
    load_openpcdet_state_dict(PointPillarsNet(PillarConfig(extra_channels=9)), tmp_path / "b.pth")
