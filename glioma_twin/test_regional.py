"""Numerical tests for a fourth, regionally matched control."""
import numpy as np
import pytest
import torch

from glioma_twin.growth import simulate


def example():
    z, y, x = np.indices((12, 16, 16))
    mask = (x > 0) | (z < 8)
    c0 = np.choose(y // 4, [0., .02, .2, .5]).astype("f") * mask
    d = np.where(x < 8, .03, .075).astype("f") * mask
    return c0, d, mask, 1.


def test_regions_use_fixed_thresholds_and_exclude_background():
    from glioma_twin.regional import region_ids
    c, d, mask, _ = example()
    ids = region_ids(*map(torch.tensor, (c, d, mask))).numpy()
    np.testing.assert_array_equal(ids[0, ::4, ::8], np.arange(1, 9).reshape(4, 2))
    assert not ids[~mask].any()


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires CUDA"))])
def test_regional_rates_preserve_previous_simulations_and_match_actual_shuffled_states(device):
    args = example()
    options = dict(ensemble=2, seed=3, shuffle_seed=303, days=(0, 1, 4), device=device)
    base = simulate(*args, **options)
    result = simulate(*args, regional=True, **options)
    for k in base:
        np.testing.assert_array_equal(result[k], base[k])
    rates, factors = result["region_rates"], result["region_factors"]
    assert rates.shape == (2, 4, 8, 6) and factors.shape == (2, 4, 8, 2)
    np.testing.assert_allclose(rates[..., [2, 5]], rates[..., [0, 3]], atol=1e-8, rtol=1e-6)
    np.testing.assert_allclose(rates[..., 1] / result["daily_rates"][..., 4, None] *
                               factors[..., 0], rates[..., 2], atol=1e-8, rtol=1e-6)
    np.testing.assert_allclose(rates[..., 4] * factors[..., 1], rates[..., 5], atol=1e-8)
    assert np.max(abs(rates[..., 1] - rates[..., 0])) > .001
    assert np.any(result["region_changed"][..., 4:])
    reg = result["regional"]
    assert not reg[:, ~args[2]].any() and np.max(np.abs(reg - base["randomized"])) > .001
    np.testing.assert_array_equal(reg[0], args[0])
    np.testing.assert_array_equal(result["regional_volumes_ml"][0],
                                  (reg >= .2).sum((1, 2, 3)) * .001)
    np.testing.assert_array_equal(result["regional_last_day_ml"][0],
                                  [np.count_nonzero(reg[-1] >= float(t)) * .001 for t in result["cutoffs"]])


def test_zero_contrast_and_empty_regions():
    c, d, mask, dx = example()
    fields = simulate(c, d * 0, mask, dx, days=(0, 2), ensemble=1, shuffle_seed=3,
                      regional=True, contrast=0)
    np.testing.assert_array_equal(fields["regional"], fields["randomized"])
    np.testing.assert_array_equal(fields["region_rates"][:, :, 1::2], 0)
    np.testing.assert_array_equal(fields["region_factors"], 1.)
    with pytest.raises(ValueError, match="shuffle"):
        simulate(c, d, mask, dx, regional=True)


def test_diffusion_subdivision_conserves_mass_and_keeps_reaction_clock():
    from glioma_twin.growth import _advance, _faces

    c = torch.zeros((6, 6, 6))
    c[2, 2, 2] = .8
    d = torch.full_like(c, .24)
    result = _advance(c, _faces(d, .5), 1., 1, 2)
    torch.testing.assert_close(result.sum(), c.sum())
    assert result.min() >= 0
    pure_reaction = _advance(c, _faces(0*d, .5), .7, 1, 2)
    torch.testing.assert_close(pure_reaction, c / (c + (1-c) * .7))


def test_refinement_applies_to_the_pde_without_rescheduling_daily_switches():
    args = example()
    options = dict(regional=True, shuffle_seed=73, ensemble=2, days=(0, 1, 3))
    coarse = simulate(*args, **options)
    fine = simulate(*args, time_refinement=2, **options)
    assert fine["region_rates"].shape[:2] == (2, 3)
    np.testing.assert_array_equal(coarse["region_changed"][:, 0], fine["region_changed"][:, 0])
    for arm in ("fk", "hybrid", "randomized", "regional"):
        assert not np.array_equal(coarse[arm][-1], fine[arm][-1])
        np.testing.assert_array_equal(fine[arm][0], args[0])
    for value in (0, 1.5):
        with pytest.raises(ValueError, match="refinement"):
            simulate(*args, time_refinement=value, **options)
