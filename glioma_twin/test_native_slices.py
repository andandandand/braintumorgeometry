"""Patient-free tests for matching axial views and separate volume measurements."""
import numpy as np
import pytest


def test_paired_plane_and_3d_volumes(tmp_path):
    from glioma_twin.native_slices import view, paired
    shape = 12, 21, 22
    labels = np.zeros(shape, 'u1')
    labels[3:7, 4:8, 8:16] = 2
    labels[4, 5:8, 10:14] = 3
    c = np.where(labels == 3, .7, 0).astype('f4')
    fields = np.stack([c.copy() for i in range(5)])
    fields[-1, 5, 6, 9] = .25
    def output(path, delta):
        np.savez(path, labels=np.roll(labels, delta, axis=0), brain=labels / 3.,
                 spacing=np.float32(1), days=[0,7,14,28,56], hybrid=np.roll(fields,delta,axis=1))
    a, b = tmp_path/'a.npz', tmp_path/'b.npz'
    output(a, 0)
    output(b, 3)
    result = paired(a, b)
    assert result[0]['z'] == 4 and result[1]['z'] == 7
    assert result[0]['tumor'] == result[1]['tumor']
    assert result[0]['ml'][0][-1] == .013 and result[0]['ml'][1][-1] == .012
    assert result[0]['scan'].startswith('data:image/png;base64,')
    labels[4, 4, 8] = 1
    output(b, 3)
    with pytest.raises(ValueError):
        paired(a, b)


def test_3d_report_requires_matching_volumes_and_full_brain(tmp_path):
    import json
    from glioma_twin.native_slices import packet_data
    pair = [dict(ml=[[.013]*5,[.012]*5], w=20,h=21,z=5)] * 2
    metadata = {}
    for key in ('native-C01','generated-C01','brain-C01','brain-B01'):
        (tmp_path/(key+'.gz')).write_bytes(b'\x1f\x8bsynthetic')
        counts = {'4:%d:%d'%(day,cut): (13 if cut==20 else 12)
                  for day in (0,7,14,28,56) for cut in (20,30)}
        metadata[key] = dict(counts={'0:0:0':333} if key.startswith('brain')
                             else {'1:0:0':23,**counts},offset_xyz_mm=[1,1,1])
    path = tmp_path/'metadata.json'
    path.write_text(json.dumps(metadata))
    assert len(packet_data(tmp_path, {'C01':pair})) == 4
    metadata['native-C01']['counts']['4:56:30'] += 1
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError):
        packet_data(tmp_path, {'C01':pair})
