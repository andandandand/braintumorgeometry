"""Synthetic controls for spatially shuffled patch histories."""
import numpy as np
import pytest
import torch

from glioma_twin.growth import _Patches, simulate


def _phantom():
    z, y, x = np.indices((13, 16, 23))
    mask = (x > 0) & ((z > 1) | (y > 5))
    density = np.exp(-((z-6)**2 + (y-7)**2 + (x-9)**2)/11).astype("f") * mask
    return density, (.03 + .09*x/x.max()).astype("f") * mask, mask, 1.


def test_permutation_preserves_full_histories_and_partial_tissue_counts():
    from glioma_twin.shuffle import permutation

    p = _Patches(torch.tensor(_phantom()[2]), 4)
    index = permutation(p, 103)
    size = p.tissue.flatten()
    assert torch.equal(index.sort().values, torch.arange(size.numel()))
    assert torch.equal(size[index], size)
    assert torch.equal(index, permutation(p, 103))
    assert not torch.equal(index, permutation(p, 104))
    active = p.active.flatten()
    series = (torch.rand((11, size.numel()), generator=torch.Generator().manual_seed(7)) < .4) & active
    moved = series[:, index]
    assert (series != moved).any()
    assert torch.equal((series[1:] ^ series[:-1]).sum(1), (moved[1:] ^ moved[:-1]).sum(1))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable"))])
def test_rate_matching_and_unmodified_reference(device):
    args = _phantom()
    options = dict(days=(0, 1, 4), ensemble=3, seed=9, device=device)
    original = simulate(*args, **options)
    result = simulate(*args, **options, shuffle_seed=1701)
    for key in original:
        np.testing.assert_array_equal(result[key], original[key])
    assert result["daily_rates"].shape == (3, 4, 5)
    rates, counts = result["daily_rates"], result["daily_counts"]
    np.testing.assert_allclose(rates[..., 0:4:2], rates[..., 1:4:2], rtol=1e-6, atol=1e-8)
    assert np.max(np.abs(rates[..., 4] - 1)) > 1e-5
    np.testing.assert_array_equal(counts[..., 0:4:2], counts[..., 1:4:2])
    assert counts.shape == (3, 4, 5) and counts[..., 4].min() > 0
    field = result["randomized"]
    np.testing.assert_array_equal(field[0], args[0])
    assert np.isfinite(field).all() and not field[:, ~args[2]].any()
    assert np.max(np.abs(field[-1] - result["hybrid"][-1])) > .001
    np.testing.assert_array_equal((field >= .2).sum((1, 2, 3)) * .001,
                                  result["randomized_volumes_ml"][0])
    cuts = result["cutoffs"]
    np.testing.assert_array_equal(cuts, [.1, .2, .3, .5])
    curves = result["last_day_volume_ml"]
    assert curves.shape == (3, 3, 4)
    for i, key in enumerate(("fk", "hybrid", "randomized")):
        expected = [np.count_nonzero(result[key][-1] >= float(t)) * .001 for t in cuts]
        np.testing.assert_array_equal(curves[0, i], expected)
    np.testing.assert_array_equal(curves[:, 1, 1], result["ensemble_volumes_ml"][:, -1])
    np.testing.assert_array_equal(curves[:, 2, 1], result["randomized_volumes_ml"][:, -1])
    replay = simulate(*args, **options, shuffle_seed=1701)
    changed = simulate(*args, **options, shuffle_seed=1702)
    np.testing.assert_array_equal(replay["randomized"], field)
    np.testing.assert_array_equal(changed["hybrid"], result["hybrid"])
    assert not np.array_equal(changed["randomized"], field)


def test_zero_contrast_and_zero_transport():
    for scale in (0, 1):
        start, d, mask, spacing = _phantom()
        fields = simulate(start, d * scale, mask, spacing, days=(0, 3), contrast=0,
                          ensemble=2, shuffle_seed=49)
        np.testing.assert_array_equal(fields["hybrid"], fields["randomized"])
        np.testing.assert_array_equal(fields["daily_rates"][..., 4], 1)
