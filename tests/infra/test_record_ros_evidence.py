import subprocess
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "infra/dev/record_ros_evidence.sh"


def test_recipe_is_valid_shell_and_follows_the_docker_rules():
    subprocess.run(["bash", "-n", str(SCRIPT)], check=True)
    text = SCRIPT.read_text()
    assert "docker run --rm" in text and "-s mcap --max-bag-duration" in text
    assert "runs/evidence/" in text and "bag_to_evidence.py" in text and "render_evidence.py" in text


def test_recipe_requires_its_arguments():
    r = subprocess.run(["bash", str(SCRIPT)], check=False, capture_output=True, text=True)
    assert r.returncode != 0 and "scenario" in r.stderr
