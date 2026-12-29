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


def test_anatomy_run_requires_the_entire_previous_grid(tmp_path):
    runner = Path(__file__).with_name("run_anatomy.sh")
    for script in ("run_anatomy.sh", "generate_anatomies.sh", "prepare_hosts.sh", "solve_hosts.sh"):
        subprocess.run(["bash", "-n", str(runner.with_name(script))], check=True)
    original = tmp_path / "out" / "C01"
    original.mkdir(parents=True)
    (original / "case.npz").write_bytes(b"stub")
    env = {**os.environ, "RUN_PARENT": str(tmp_path), "TWIN_RUNTIME": str(tmp_path),
           "COHORT_RUN": str(tmp_path)}
    run = subprocess.run(["bash", str(runner)], text=True, capture_output=True, env=env)
    assert run.returncode != 0 and "C02" in run.stderr
    assert list(tmp_path.iterdir()) == [tmp_path / "out"]


def test_reference_audit_computes_both_solvers_and_never_replaces_disagreement(tmp_path, monkeypatch):
    import numpy as np
    import pytest
    from glioma_twin import solve_anatomy as solver
    for i in range(1,11):
        for j in range(1,11):
            folder = tmp_path / f"B{i:02d}" / f"C{j:02d}"
            folder.mkdir(parents=True)
            (folder / "case.npz").touch()
    calls = []

    def fake(folder, sparse):
        calls.append(sparse)
        return {"field": np.array([1])}, {"day": 56}

    monkeypatch.setattr(solver, "compute", fake)
    solver.run(tmp_path, replay=2, full_grid=False)
    assert calls.count(False) == 2 and calls.count(True) == 100
    path = tmp_path / "B01/C01/comparison.npz"
    np.savez(path, field=np.array([2]))
    with pytest.raises(ValueError, match="Replay differs"):
        solver.run(tmp_path, replay=2, full_grid=False)
    with np.load(path) as evidence:
        assert evidence["field"].item() == 2


def test_control_requires_an_existing_pair_before_creating_a_job(tmp_path):
    runner = Path(__file__).with_name("run_control.sh")
    subprocess.run(["bash", "-n", str(runner)], check=True)
    run = subprocess.run(["bash", str(runner)], text=True, capture_output=True,
                         env={**os.environ, "REFERENCE_RUN": str(tmp_path),
                              "RUN_PARENT": str(tmp_path)})
    assert run.returncode != 0 and "two-model" in run.stderr
    assert not list(tmp_path.iterdir())


def test_four_arm_runner_requires_a_separate_three_arm_reference(tmp_path):
    pair = tmp_path / "pair"
    (pair / "out").mkdir(parents=True)
    for name in ("case.npz", "comparison.npz"):
        (pair / "out" / name).write_bytes(b"synthetic stub")
    runner = Path(__file__).with_name("run_control.sh")
    result = subprocess.run(["bash", str(runner)], text=True, capture_output=True,
                            env={**os.environ, "RUN_PARENT": str(tmp_path),
                                 "REFERENCE_RUN": str(pair), "THREE_MODEL_RUN": str(tmp_path)})
    assert result.returncode != 0 and "three-model" in result.stderr
    assert list(tmp_path.iterdir()) == [pair]


def test_cohort_runner_preflight_stays_private(tmp_path):
    runner = Path(__file__).with_name("run_cohort.sh")
    for path in (runner, runner.with_name("render_cohort.sh"), runner.with_name("refine_cohort.sh")):
        subprocess.run(["bash", "-n", str(path)], check=True)
    view = tmp_path / "input"
    view.mkdir()
    for name in ("test.json", "train.json", "validation.json"):
        (view / name).touch()
    env = {**os.environ, "RUN_PARENT": str(tmp_path), "BRATS_DIR": str(view),
           "TWIN_RUNTIME": str(tmp_path)}
    run = subprocess.run(["bash", str(runner)], text=True, capture_output=True, env=env)
    assert run.returncode != 0 and "training-input" in run.stderr
    (view / "test.json").unlink()
    run = subprocess.run(["bash", str(runner)], text=True, capture_output=True, env=env)
    assert run.returncode != 0 and "pilot" in run.stderr
    assert list(tmp_path.iterdir()) == [view]
