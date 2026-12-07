import json
import sys
import types

import pytest

onnx = pytest.importorskip("onnx")
from onnx import TensorProto, helper

from hybrid_av.perception.build_engine import build_engine


def _install_fakes(monkeypatch, flags):
    calls = []

    class Config:
        def set_memory_pool_limit(self, *a):
            pass

        def set_flag(self, f):
            calls.append(f)

    class Builder:
        def __init__(self, logger):
            pass

        def create_network(self, f):
            return object()

        def create_builder_config(self):
            return Config()

        def build_serialized_network(self, network, config):
            return b"engine"

    class Parser:
        num_errors = 0

        def __init__(self, network, logger):
            pass

        def parse_from_file(self, p):
            return True

    trt = types.SimpleNamespace(
        Logger=type("Logger", (), {"WARNING": 0, "__init__": lambda self, level: None}),
        Builder=Builder,
        OnnxParser=Parser,
        MemoryPoolType=types.SimpleNamespace(WORKSPACE=0),
        BuilderFlag=types.SimpleNamespace(**flags),
        __version__="fake",
    )
    torch = types.SimpleNamespace(cuda=types.SimpleNamespace(get_device_name=lambda i: "fake gpu"))
    monkeypatch.setitem(sys.modules, "tensorrt", trt)
    monkeypatch.setitem(sys.modules, "torch", torch)
    return calls


def _onnx(path, dtype):
    w = helper.make_tensor("w", dtype, [1], [1.0])
    vi = lambda n: helper.make_tensor_value_info(n, dtype, [1])
    g = helper.make_graph([helper.make_node("Add", ["x", "w"], ["y"])], "g", [vi("x")], [vi("y")], [w])
    onnx.save(helper.make_model(g), str(path))
    return path


@pytest.mark.parametrize("has_flag", [True, False])
def test_build_engine_fp16_flag(tmp_path, monkeypatch, has_flag):
    calls = _install_fakes(monkeypatch, {"FP16": "FP16"} if has_flag else {"INT8": "INT8"})
    out = build_engine(_onnx(tmp_path / "m.onnx", TensorProto.FLOAT), tmp_path / "m.engine", fp16=True)
    meta = json.loads(out.with_name(out.name + ".json").read_text())
    assert calls == (["FP16"] if has_flag else [])
    assert meta["fp16"] is has_flag


def test_build_engine_typed_fp16_onnx_recorded(tmp_path, monkeypatch):
    _install_fakes(monkeypatch, {"INT8": "INT8"})  # TensorRT 11: no FP16 flag, precision is the ONNX's
    out = build_engine(_onnx(tmp_path / "m.onnx", TensorProto.FLOAT16), tmp_path / "m.engine", fp16=True)
    assert json.loads(out.with_name(out.name + ".json").read_text())["fp16"] is True
