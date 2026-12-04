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


def test_figures_ignore_user_matplotlibrc(tmp_path):
    """PNG bytes must not depend on a local matplotlibrc (CI diffs them)."""
    rc = tmp_path / "rc"
    rc.mkdir()
    (rc / "matplotlibrc").write_text("font.family: monospace\nfigure.dpi: 50\n")
    empty = tmp_path / "empty"
    empty.mkdir()
    outs = []
    for name, rcdir in (("a", rc), ("b", empty)):
        env = {**os.environ, "PYTHONPATH": str(SRC), "MATPLOTLIBRC": str(rcdir)}
        proc = subprocess.run([sys.executable, "-m", "liverml", "run", "--out", name],
                              cwd=tmp_path, env=env, capture_output=True, text=True)
        assert proc.returncode == 0, proc.stderr
        outs.append(tmp_path / name)
    for png in ("confusion_holdout.png", "feature_importance.png"):
        assert (outs[0] / png).read_bytes() == (outs[1] / png).read_bytes(), png
