import importlib.util
import subprocess
import sys
import types
from pathlib import Path

import numpy as np

LAUNCHER = Path(__file__).resolve().parents[2] / "scripts" / "train_pcdet.py"


def test_launcher_stubs_argo2_and_forwards_args(tmp_path):
    root = tmp_path / "pcdet_root"
    (root / "pcdet" / "datasets").mkdir(parents=True)
    (root / "tools").mkdir()
    (root / "pcdet" / "__init__.py").write_text("")
    (root / "pcdet" / "datasets" / "__init__.py").write_text(
        "from .argo2.argo2_dataset import Argo2Dataset\n"
    )
    (root / "tools" / "test.py").write_text("X = 1\n")
    out = tmp_path / "argv.txt"
    (root / "tools" / "train.py").write_text(
        "import sys\nimport pcdet.datasets\nfrom test import X\n"
        f"open({str(out)!r}, 'w').write('|'.join(sys.argv[1:]))\n"
    )
    r = subprocess.run(
        [
            sys.executable,
            str(LAUNCHER),
            "--pcdet-root",
            str(root),
            "train",
            "--",
            "--cfg_file",
            "a.yaml",
            "--epochs",
            "3",
        ],
        env={"PYTHONPATH": str(root)},
        check=False,
        capture_output=True,
        text=True,
        cwd=tmp_path,
    )
    assert r.returncode == 0, r.stderr
    assert out.read_text() == "--cfg_file|a.yaml|--epochs|3"


def test_install_paint_dropout_registers_method(monkeypatch):
    spec = importlib.util.spec_from_file_location("train_pcdet", LAUNCHER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for name in (
        "pcdet",
        "pcdet.datasets",
        "pcdet.datasets.augmentor",
        "pcdet.datasets.augmentor.data_augmentor",
    ):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    aug = type("DataAugmentor", (), {})
    sys.modules["pcdet.datasets.augmentor.data_augmentor"].DataAugmentor = aug
    mod.install_paint_dropout()
    pts = np.ones((4, 13), np.float32)
    inst = aug()
    for prob, zeroed in ((1.0, True), (0.0, False)):
        step = inst.paint_dropout(
            config={"PROB": prob, "PAINT_COLUMNS": [4, 12]}
        )  # data_dict None: a partial
        out = step(data_dict={"points": pts.copy()})["points"]
        assert (out[:, 4:13] == 0).all() == zeroed
        assert (out[:, :4] == 1).all() and (out[:, 13:] == 1).all()
