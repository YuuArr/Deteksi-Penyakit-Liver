import os
import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
FILES = (
    "replication.csv",
    "leak_demo.csv",
    "holdout.csv",
    "results.md",
    "confusion_holdout.png",
    "feature_importance.png",
)


def _run(args, cwd):
    env = {**os.environ, "PYTHONPATH": str(SRC)}
    return subprocess.run(
        [sys.executable, "-m", "liverml", *args], cwd=cwd, env=env, capture_output=True, text=True
    )


def test_cli_writes_files(tmp_path):
    from liverml.report import write_results

    written = write_results(tmp_path / "out")
    assert {p.name for p in written} == set(FILES)
    for name in FILES:
        assert (tmp_path / "out" / name).stat().st_size > 0
    text = (tmp_path / "out" / "results.md").read_text()
    assert "Paper (as reported)" in text
    assert "Held-out" in text


def test_cli_runs_from_other_cwd(tmp_path):
    proc = _run(["run", "--out", "res"], cwd=tmp_path)
    assert proc.returncode == 0, proc.stderr
    assert (tmp_path / "res" / "results.md").exists()


def test_cli_bad_command(tmp_path):
    assert _run(["nope"], cwd=tmp_path).returncode == 2
