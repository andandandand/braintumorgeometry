"""Small synthetic volumes only."""
import numpy as np
import pytest
from glioma_twin import prepare_native as native


def example():
    a = np.broadcast_to(np.arange(1, 21, dtype='f4'), (8, 12, 20)).copy()
    mask = np.ones_like(a, bool)
    labels = np.zeros_like(a, 'u1')
    labels[3:6, 3:6, 2:5] = 2
    labels[4, 4, 3] = 3
    labels[4, 4, 2] = 1
    return a, mask, labels


def test_tissue_prior_and_sensitivity():
    a, mask, labels = example()
    mask[0] = False
    a[0] = 0
    brain, d, raw, qc = native.tissue(a, mask, labels)
    assert d.dtype == raw.dtype == brain.dtype == np.float32
    assert not d[~mask].any() and not raw[~mask].any()
    assert qc['reflected_fraction'] == 1
    assert np.array_equal(d[labels>0], d[:,:,::-1][labels>0])
    assert np.array_equal(raw[labels==0], d[labels==0])
    assert np.any(raw[labels>0] != d[labels>0])
    assert np.allclose([d[mask].min(), d[mask].max()], [.03,.12])
    a[labels>0] = 10000
    _, changed, direct, _ = native.tissue(a, mask, labels)
    assert np.array_equal(d, changed) and not np.array_equal(raw, direct)


def test_midline_and_missing_tissue():
    a, mask, labels = example()
    labels |= labels[:,:,::-1].copy()
    _, d, _, qc = native.tissue(a, mask, labels)
    assert qc['reflected_fraction'] == 0
    assert np.allclose(d[labels>0], np.median(d[mask & (labels==0)]))
    mask[4,4,3] = False
    with pytest.raises(ValueError):
        native.tissue(a, mask, labels)


def test_orientation_and_halo():
    a, mask, labels = example()
    affine = np.diag([-1., 1., 1., 1.])
    affine[0,3] = 16
    ras, grid = native.orient(a, affine)
    assert np.array_equal(ras, a[:,:,::-1]) and grid[0,3] == -3
    assert ras.flags.c_contiguous
    with pytest.raises(ValueError):
        native.orient(a, np.diag([2.,1.,1.,1.]))
    density = native._initial_density(labels, mask)
    ref = np.pad(labels, ((2,1),(3,2),(4,1)))
    start = np.pad(density, ((2,1),(3,2),(4,1)))
    qc = native.baseline(labels, density, ref, start)
    assert qc['changed_density_voxels'] == 0
    assert qc['native_day0_ml'] == qc['reference_day0_ml']
    ref[6,7,7] = 2
    with pytest.raises(ValueError):
        native.baseline(labels, density, ref, start)


def test_broken_inputs():
    a, mask, labels = example()
    with pytest.raises(ValueError):
        native.tissue(a * 0, mask, labels)
    with pytest.raises(ValueError):
        native.tissue(np.ones_like(a), mask, labels)


def test_training_scan_pairing_and_corrupt_channel(tmp_path, monkeypatch):
    import hashlib
    import json
    import nibabel as nib
    from glioma_inverse import brats_masks

    a, mask, labels = example()
    monkeypatch.setattr(brats_masks, 'SHAPE', a.T.shape)
    monkeypatch.setattr(native, 'LESIONS', ('C01',))
    reference = tmp_path/'cross/B01/C01'
    reference.mkdir(parents=True)
    np.savez(reference/'case.npz', labels=np.pad(labels[:,:,::-1], ((0,2),(4,2),(5,5))))
    name = 'BraTS-GLI-12345-000'
    view = tmp_path/'training-input'
    target = view/'images'/name
    target.mkdir(parents=True)
    files = []
    affine = np.diag([-1.,1.,1.,1.])
    affine[0,3] = 19
    for channel in (*native.MRI, 'seg'):
        path = target/(channel+'.nii.gz')
        nib.save(nib.Nifti1Image((labels if channel == 'seg' else a).T,affine), path)
        files.append(dict(modality=channel, path=str(path.relative_to(view)),
                          sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    (view/'train.json').write_text(json.dumps(dict(seed=2027,split='train',
        cases=[dict(case_id=name, files=files)])))
    (case, actual, grid, support, scan), = native.matches(view, tmp_path/'cross')
    assert case == 'C01' and np.array_equal(grid,np.eye(4))
    assert np.array_equal(actual, labels[:,:,::-1]) and np.array_equal(scan,a[:,:,::-1])
    assert np.array_equal(support, mask)
    (target/'t2f.nii.gz').write_bytes(b'bad')
    with pytest.raises(ValueError, match="checksum"):
        list(native.matches(view, tmp_path/'cross'))


def test_sensitivity_requires_observed_t1():
    a, mask, labels = example()
    a[4,4,3] = 0
    with pytest.raises(ValueError, match="T1"):
        native.tissue(a, mask, labels)
