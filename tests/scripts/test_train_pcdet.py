import subprocess
import sys
from pathlib import Path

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
