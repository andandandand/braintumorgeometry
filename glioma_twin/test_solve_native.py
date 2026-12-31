from pathlib import Path
import subprocess
import pytest


def test_bad_root_rejected_before_solving(tmp_path):
    from glioma_twin.solve_native import run
    with pytest.raises(ValueError, match='incomplete'):
        run(tmp_path, replay=False)


def test_runner_usage_and_training_guard(tmp_path):
    runner = Path(__file__).with_name('run_native.sh').read_text()
    subprocess.run(['bash','-n',str(Path(__file__).with_name('run_native.sh'))], check=True)
    assert '--network none' in runner and '$view:/input:ro' in runner
    assert '$cross:/cross:ro' in runner and 'test.json' in runner
    assert '$view' not in runner.split('native|observed)')[-1]
