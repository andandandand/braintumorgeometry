"""Numerical and output contracts for the research simulator, using synthetic data."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch


def phantom():
    c0 = np.zeros((5, 7, 11), dtype=np.float32)
    c0[1:4, 2:5, :3] = 0.75
    mask = np.ones_like(c0, dtype=bool)
    mask[:, :, 5] = False  # Disconnected compartments, including the outer faces.
    return dict(c0=c0, mask=mask, brain=mask.astype(np.float32),
                labels=(c0 > 0).astype(np.uint8),
                diffusion=np.full_like(c0, 0.2), spacing=np.array(1.0))


def test_cli_preserves_input_and_reports_physical_metrics(tmp_path):
    source, target = tmp_path / "source.npz", tmp_path / "run.npz"
    case = phantom()
    np.savez(source, **case)
    result = subprocess.run(
        [sys.executable, str(Path(__file__).with_name("growth.py")),
         "--input", str(source), "--out", str(target), "--device", "cpu"],
        capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert all(p.stat().st_mode & 0o077 == 0 for p in (target, target.with_suffix(".json")))
    with np.load(target) as output:
        for key in case:
            np.testing.assert_array_equal(output[key], case[key])
        np.testing.assert_array_equal(output["days"], [0, 7, 14, 28, 56])
        for name in ("fk", "hybrid", "hybrid_mean", "hybrid_std"):
            field = output[name]
            assert field.shape == (5, 5, 7, 11) and field.dtype == np.float32
            np.testing.assert_array_equal(field[0], 0 if name == "hybrid_std" else case["c0"])
            assert not field[..., 5:].any()
        assert output["hybrid_std"][-1].max() > 0
        fk, ca = output["fk"][-1], output["hybrid"][-1]
    metrics = json.loads(target.with_suffix(".json").read_text())
    first, last = metrics["frames"][0], metrics["frames"][-1]
    assert first["fk_volume_ml"] == pytest.approx(0.027)
    assert first["hybrid_integral_ml"] == pytest.approx(0.02025)
    assert first["ensemble_volume_mean_ml"] == pytest.approx(0.027)
    assert first["ensemble_volume_std_ml"] == 0
    assert first["dice"] == 1 and first["mae"] == 0
    assert last["mae"] == pytest.approx(np.abs(fk - ca)[case["mask"]].mean())
    assert last["mae"] > 0


def test_two_voxels_use_harmonic_interface_and_spacing():
    from glioma_twin.growth import simulate

    start = np.array([[[1.0, 0.0]]], np.float32)
    d = np.array([[[0.1, 0.3]]], np.float32)
    # Harmonic face conductivity = 0.15 mm²/d, h = 2 mm, one day.
    frames = simulate(start, d, np.ones_like(start, bool), 2., days=(0, 1),
                      rho=0, contrast=0, ensemble=1)
    np.testing.assert_allclose(frames["fk"][1, 0, 0], [0.9625, 0.0375])
    np.testing.assert_array_equal(frames["hybrid"], frames["fk"])


def test_no_growth_conserves_mass_and_respects_barriers_even_at_high_diffusion():
    from glioma_twin.growth import simulate

    case = phantom()
    fields = simulate(case["c0"], case["diffusion"] * 9, case["mask"], 1.,
                      rho=0, ensemble=1, days=(0, 1, 3))
    for key in ("fk", "hybrid"):
        field = fields[key]
        assert not field[..., 5:].any()
        assert field.min() >= 0 and field.max() <= 1
        np.testing.assert_allclose(field.sum((1, 2, 3)), 20.25, rtol=2e-6)


def test_no_diffusion_matches_analytic_logistic_and_equal_rates_collapse():
    from glioma_twin.growth import simulate

    case = phantom()
    start = case["c0"]
    fields = simulate(start, np.zeros_like(start), case["mask"], 1.,
                      rho=0.1, contrast=0, ensemble=2, days=(0, 10))
    np.testing.assert_allclose(fields["fk"][-1], start / (start + (1 - start) / np.e),
                               rtol=1e-6)
    np.testing.assert_array_equal(fields["fk"], fields["hybrid"])
    assert not fields["hybrid_std"].any()


def test_seeded_ensemble_is_reproducible_and_streamed_correctly():
    from glioma_twin.growth import simulate

    case = phantom()
    args = case["c0"], case["diffusion"], case["mask"], 1.
    runs = simulate(*args, days=(0, 7), seed=4, ensemble=2)
    first = simulate(*args, days=(0, 7), seed=4, ensemble=1)
    second = simulate(*args, days=(0, 7), seed=5, ensemble=1)
    np.testing.assert_array_equal(first["fk"], second["fk"])
    np.testing.assert_array_equal(first["hybrid"], runs["hybrid"])
    assert not np.array_equal(first["hybrid"], second["hybrid"])
    stack = np.stack([first["hybrid"], second["hybrid"]])
    np.testing.assert_allclose(runs["hybrid_mean"], stack.mean(0), atol=1e-7)
    np.testing.assert_allclose(runs["hybrid_std"], stack.std(0), atol=1e-7)


def test_varying_switch_contrast_keeps_the_same_reference_and_equal_rates_collapse():
    from glioma_twin.growth import simulate

    case = phantom()
    args = case["c0"], case["diffusion"], case["mask"], 1.
    uniform = simulate(*args, days=(0, 3), contrast=0, ensemble=1)
    varied = simulate(*args, days=(0, 3), contrast=0.9, ensemble=1)
    np.testing.assert_array_equal(uniform["fk"], varied["fk"])
    np.testing.assert_allclose(uniform["fk"], uniform["hybrid"], atol=1e-6)


def test_rejects_nonphysical_inputs():
    from glioma_twin.growth import simulate

    case = phantom()
    args = case["c0"], case["diffusion"], case["mask"], 1.
    for options in (dict(rho=-1), dict(ensemble=0), dict(contrast=1.5),
                    dict(days=(0, 2, 1)), dict(patch_mm=2.5)):
        with pytest.raises(ValueError):
            simulate(*args, **options)
    for value in (np.nan, 1.5, -0.5):
        case["c0"][0, 0, 0] = value
        with pytest.raises(ValueError):
            simulate(*args)
    case["c0"][0, 0, 0] = 0
    case["c0"][0, 0, 5] = 0.1
    with pytest.raises(ValueError):
        simulate(*args)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_matches_cpu_for_deterministic_solver():
    from glioma_twin.growth import simulate

    case = phantom()
    args = case["c0"], case["diffusion"], case["mask"], 1.
    cpu = simulate(*args, days=(0, 7), ensemble=1)
    cuda = simulate(*args, days=(0, 7), ensemble=1, device="cuda")
    np.testing.assert_allclose(cpu["fk"], cuda["fk"], atol=1e-6)
    assert cuda["hybrid"][-1].max() > 0 and not cuda["hybrid"][..., 5:].any()
