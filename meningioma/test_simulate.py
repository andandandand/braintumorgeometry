"""Numerical checks using artificial fields only."""
import numpy as np
import pytest

from simulate import evolve, initial_field, transport, velocity


def test_pressure_divergence_and_dural_wall():
    source = np.random.default_rng(42).random((8, 11, 12))
    h = 0.7
    faces = velocity(source, h)
    np.testing.assert_array_equal(faces[0][0], 0)
    div = sum(np.diff(v, axis=k) / h for k, v in enumerate(faces))
    np.testing.assert_allclose(div, source, atol=1e-12)
    for k, v in enumerate(faces):
        assert np.all(v.take(0, axis=k) <= 0)
        assert np.all(v.take(-1, axis=k) >= 0)


def test_closed_transport_conserves_mass_and_moves_in_correct_direction():
    c = np.zeros((7, 9, 15))
    c[2:5, 3:6, 6:9] = 0.8
    v = [np.zeros(np.array(c.shape) + e) for e in np.eye(3, dtype=int)]
    v[2][:, :, 1:-1] = 0.4
    dc = transport(c, v, 0.1, 1.0)
    assert abs(dc.sum()) < 1e-12
    assert (dc * np.arange(15)).sum() == pytest.approx(0.4 * c.sum())


def test_open_faces_account_for_all_transport_loss():
    c = np.random.default_rng(7).random((9, 8, 11))
    h = 0.6
    faces = velocity(0.2 * c, h)
    outflow = 0.0
    for k, face in enumerate(faces):
        outflow += (face.take(-1, axis=k) * c.take(-1, axis=k)).sum()
        outflow -= (face.take(0, axis=k) * c.take(0, axis=k)).sum()
    loss = -transport(c, faces, 0.35, h).sum() * h**3
    assert loss == pytest.approx(outflow * h**2, abs=1e-12)


def test_diffusion_only_spreads_inside_wall():
    c = np.zeros((8, 10, 10))
    c[0, 5, 5] = 1
    end = evolve(c, h=1, years=1, steps=24, a=0, diffusivity=0.1)[-1]
    assert end.sum() == pytest.approx(1.0, abs=1e-12)
    assert end.min() >= 0 and end.max() < 1
    assert end[1, 5, 5] > end[-1, 5, 5] * 100


def test_uniform_material_fraction_follows_logistic_law():
    c = np.full((7, 9, 10), 0.3)
    end = evolve(c, h=1, years=1, steps=48, a=0.2, b=0, diffusivity=0.2)[-1]
    expected = 1 / (1 + (1 / 0.3 - 1) * np.exp(-0.2))
    np.testing.assert_allclose(end, expected, atol=1e-6)


@pytest.mark.parametrize("d", [0.0, 0.35])
def test_integrated_growth_and_reflection_symmetry(d):
    c = initial_field(h=2)
    fields = evolve(c, h=2, years=2, steps=12, diffusivity=d)
    assert fields.shape == (3, *c.shape)
    np.testing.assert_array_equal(fields[0], c)
    exact = np.exp(0.22 / 0.25 * (1 - np.exp(-0.25 * 2)))
    assert fields[-1].sum() / c.sum() == pytest.approx(exact, rel=1e-4)
    assert fields.min() >= 0 and fields.max() <= 1
    np.testing.assert_allclose(fields[-1], fields[-1, :, :, ::-1], atol=1e-12)


def test_unstable_and_negative_diffusion_are_rejected():
    for d in (-1.0, 2.0):
        with pytest.raises(ValueError):
            evolve(initial_field(h=2), h=2, years=1, steps=1, diffusivity=d)
