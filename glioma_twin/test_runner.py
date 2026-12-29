"""The replay script must fail closed without a restricted training view."""
from pathlib import Path
import subprocess
import os


def test_rejects_unrestricted_input_before_starting_a_job(tmp_path):
    runner = Path(__file__).with_name("run_spark.sh")
    assert runner.is_file()
    subprocess.run(["bash", "-n", str(runner)], check=True)
    view = tmp_path / "input"
    view.mkdir()
    for name in ("test.json", "train.json", "validation.json"):
        (view / name).touch()
    run = subprocess.run(["bash", str(runner)], text=True, capture_output=True,
                         env={**os.environ, "BRATS_DIR": str(view), "RUN_PARENT": str(tmp_path)})
    assert run.returncode != 0 and "training-input" in run.stderr
    assert list(tmp_path.iterdir()) == [view]


def test_control_requires_an_existing_pair_before_creating_a_job(tmp_path):
    runner = Path(__file__).with_name("run_control.sh")
    subprocess.run(["bash", "-n", str(runner)], check=True)
    run = subprocess.run(["bash", str(runner)], text=True, capture_output=True,
                         env={**os.environ, "REFERENCE_RUN": str(tmp_path),
                              "RUN_PARENT": str(tmp_path)})
    assert run.returncode != 0 and "two-model" in run.stderr
    assert not list(tmp_path.iterdir())
