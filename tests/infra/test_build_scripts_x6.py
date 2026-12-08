import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
BUILD = [ROOT / "infra/dev/build_acados.sh", ROOT / "infra/runpod/x6/build_acados.sh"]


@pytest.mark.parametrize("path", BUILD, ids=lambda p: p.parent.parent.name)
def test_scripts_are_executable_and_pin_v0_6_1(path):
    assert os.access(path, os.X_OK)
    text = path.read_text()
    assert "v0.6.1" in text and "--recursive" in text
    assert "sudo" not in text
    assert "$HOME/.local/acados" in text or "/opt/acados" in text
    assert "set -euo pipefail" in text


def test_run_nmpc_tests_prefers_host_then_container():
    text = (ROOT / "infra/dev/run_nmpc_tests.sh").read_text()
    assert os.access(ROOT / "infra/dev/run_nmpc_tests.sh", os.X_OK)
    assert 'python -c "import acados_template"' in text
    assert text.index('python -c "import acados_template"') < text.index("docker run")


def test_install_acados_pod_dry_run():
    path = ROOT / "infra/runpod/install_acados.sh"
    r = subprocess.run([path, "--dry-run"], capture_output=True, text=True, check=False)
    assert r.returncode == 0, r.stderr
    assert "v0.6.1" in r.stdout and "/workspace/acados" in r.stdout and "/opt/venv" in r.stdout
    assert subprocess.run([path, "--bogus"], capture_output=True, check=False).returncode == 1
