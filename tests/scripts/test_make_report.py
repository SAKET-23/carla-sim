import subprocess
import sys

from tests.eval.synth import make_bench


def test_report_h_table_has_holm_column(tmp_path):
    make_bench(tmp_path / "b")
    subprocess.run(
        [
            sys.executable,
            "scripts/make_report.py",
            "--bench",
            str(tmp_path / "b"),
            "--out",
            str(tmp_path / "o"),
        ],
        check=True,
    )
    t5 = (tmp_path / "o/table5.md").read_text()
    assert "raw p" in t5 and "Holm p" in t5 and "verdict" in t5
    assert all(f"H{i}" in t5 for i in range(1, 9))
    assert all((tmp_path / "o" / f"table{i}.md").exists() for i in (1, 3, 4, 5))
