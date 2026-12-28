"""Known geometry, correspondence and pairing checks for the post hoc diagnostic."""
import json

import numpy as np
import pytest
from scipy import ndimage as ndi

from cv.data import folds


def _sphere(radius=10):
    z, y, x = np.ogrid[-15:16, -15:16, -15:16]
    return z*z + y*y + x*x <= radius**2


def test_convex_sphere_and_independent_dense_stencil():
    from shape_study.curvature_metric import features

    mask = _sphere()
    points, weights, values = features(mask)
    assert np.average(values, weights=weights) == pytest.approx(.1, abs=.01)
    # Independent full-field curvature, including the zero extension beyond the scan.
    field = ndi.gaussian_filter(np.pad(mask, 12).astype(float), 2., mode="constant")
    grad = np.array(np.gradient(field))
    normals = grad / np.sqrt((grad**2).sum(axis=0) + .01**2)
    h = -.5 * sum(np.gradient(normals[j], axis=j) for j in range(3))
    np.testing.assert_allclose(values, h[tuple((points + 12).T)], atol=1e-12)


def test_symmetry_identity_and_translation_preserve_physical_coordinates():
    from shape_study.curvature_metric import curvature_error

    a, b = _sphere(), _sphere(6)
    assert curvature_error(a, a) == 0
    err = curvature_error(a, b)
    assert err > 0
    assert curvature_error(b, a) == pytest.approx(err)
    # A joint move takes a to a scan edge. A relative move changes correspondence.
    assert curvature_error(np.roll(a, 5, 0), np.roll(b, 5, 0)) == pytest.approx(err)
    assert curvature_error(a, np.roll(a, 3, 0)) > 0


def test_empty_prediction_and_bad_reference():
    from shape_study.curvature_metric import curvature_error

    mask = _sphere()
    assert curvature_error(mask & False, mask) is None
    with pytest.raises(ValueError):
        curvature_error(mask, mask & False)
    with pytest.raises(ValueError):
        curvature_error(mask[:1], mask)


def test_run_only_on_verified_paired_masks(tmp_path, capsys):
    from shape_study.curvature_metric import run

    receipt = dict(replayed_masks=60, exact_mask_match=False, held_out_patients=20)
    record = tmp_path / "verification.json"
    record.write_text(json.dumps(receipt))
    with pytest.raises(ValueError):
        run(tmp_path)
    receipt["exact_mask_match"] = True
    record.write_text(json.dumps(receipt))
    ref = np.zeros((10, 10, 10), bool)
    ref[2:8, 2:8, 2:8] = True
    small = np.zeros_like(ref)
    small[3:7, 3:7, 3:7] = True
    for fold, (_, hold) in enumerate(folds(), 1):
        for i in hold:
            np.save(tmp_path / f"target_{i:02d}.npy", ref)
            for arm, mask in (("split", small), ("curvature", ref), ("roughness", ref)):
                dest = tmp_path / f"f{fold}_{arm}"
                dest.mkdir(exist_ok=True)
                valid = (arm, i) not in {("curvature", 1), ("roughness", 2)}
                np.savez(dest / f"pred_{i:02d}.npz", mask=mask & valid)
    run(tmp_path)
    result = json.loads((tmp_path / "curvature_summary.json").read_text())
    assert result == json.loads(capsys.readouterr().out)
    assert result["arms"]["curvature"]["n"] == 19
    assert result["arms"]["split"]["n"] == 20
    assert result["curvature_minus_split"]["wins"] == 19
    assert result["roughness_minus_split"]["ci95"][1] < 0
    assert result["roughness_minus_curvature"]["ties"] == 18
    assert "index" not in json.dumps(result)
