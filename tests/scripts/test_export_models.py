import importlib.util
from pathlib import Path

import onnx
import pytest
import torch

from hybrid_av.perception.pillars import PillarConfig, PointPillarsNet

_S = Path(__file__).resolve().parents[2] / "scripts"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, _S / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize(
    "precision, dtype", [("fp32", onnx.TensorProto.FLOAT), ("fp16", onnx.TensorProto.FLOAT16)]
)
def test_detector_onnx_follows_precision_and_config_path(tmp_path, precision, dtype):
    em = _load("export_models")
    pc = {"pc_range": [-5.12, -5.12, -1, 5.12, 5.12, 5], "voxel": [0.16, 0.16, 6.0], "max_points": 8,
          "max_pillars": 100, "anchors": [[3.9, 1.6, 1.56, 0.78]] * 3}  # fmt: skip
    torch.save(PointPillarsNet(PillarConfig.from_dict(pc)).state_dict(), tmp_path / "c.pth")
    cfg = {"checkpoint": str(tmp_path / "c.pth"), "onnx": str(tmp_path / "sub/pp.onnx"), "pillars": pc}
    path = em.export_detector(cfg, precision)
    assert path == tmp_path / "sub/pp.onnx"
    g = onnx.load(path).graph
    ins = {i.name: i.type.tensor_type.elem_type for i in g.input}
    assert ins["pillar_features"] == dtype and ins["coords"] == onnx.TensorProto.INT32
