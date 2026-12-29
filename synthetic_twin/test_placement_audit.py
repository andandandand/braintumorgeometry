"""Small public fixtures for the independent masked-run audit."""
import csv
import hashlib
import json

import numpy as np
import pytest
import zarr

from synthetic_twin.placement_audit import audit, verify_inventory
from synthetic_twin.placement_input import verify
from synthetic_twin.placement_run import run
from synthetic_twin.test_placement import source


@pytest.fixture
def case(tmp_path):
    p,_=source(tmp_path)
    initial=tmp_path/'initial.npz'
    np.savez(initial,**verify(p,p,side=12))
    archive=tmp_path/'private.zarr'
    root=tmp_path/'run'
    run(initial,root,seed=12,days=2,device='cpu')
    return initial,root,tmp_path/'audit',archive


def test_lossless_audit_and_inventory(case):
    initial,root,out,archive=case
    result=audit(*case,expected_days=2,inventory=True)
    assert result==json.loads((out/'audit.json').read_text())
    assert result['passed'] and result['snapshots']==12 and result['field_chunks']==72
    assert result['maximum_oxygen_residual']<1.e-6
    assert result['maximum_regional_error']<1.e-7
    assert result['maximum_global_error']==0.
    with (out/'daily.csv').open() as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==12 and {(r['arm'],r['day']) for r in rows}=={
        (f'M{i}',str(t)) for i in range(1,5) for t in range(3)}
    z=zarr.open_group(store=str(archive),mode='r')
    assert z.metadata.zarr_format==3 and z.attrs['private']
    with np.load(initial,allow_pickle=False) as src:
        for name in ('mask','brain','labels','diffusion'):
            np.testing.assert_array_equal(src[name],z[name][:])
    mask=z['mask'][:]
    with np.load(root/'M3/day002.npz',allow_pickle=False) as f:
        for k in 'PINEOV':
            y=z['M3/'+k]
            assert y.dtype==f[k].dtype and y.shape==(3,int(mask.sum()))
            restored=np.zeros(mask.shape,dtype=y.dtype)
            restored[mask]=y[2]
            assert restored.tobytes()==f[k].tobytes()
    inventory=out/'inventory.json'
    assert hashlib.sha256(inventory.read_bytes()).hexdigest()==result['inventory_sha256']
    assert verify_inventory(archive,inventory)==result['zarr_assets']
    chunk=archive/'M3/O/c/2/0'
    chunk.write_bytes(b'changed')
    with pytest.raises(ValueError,match='inventory'):
        verify_inventory(archive,inventory)


@pytest.mark.parametrize('bad,reason',[
    ('dates','dates'),('threshold','count_020'),('outside','outside'),('oxygen','oxygen'),
    ('initial','baseline'),('factor','factor'),('balance','balance'),('group','group')])
def test_failure_cannot_publish_passing_audit(case,bad,reason):
    initial,root,out,archive=case
    if bad=='dates':
        (root/'M2/day002.npz').unlink()
    elif bad in ('threshold','balance'):
        filename=root/'daily.jsonl'
        rows=[json.loads(line) for line in filename.read_text().splitlines()]
        row=rows[1]['arms']['M3']
        if bad=='threshold':
            row['count_020']+=1
        else:
            row['ledger']['division_ml']+=.01
        filename.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    else:
        replay=bad in ('factor','group')
        filename=root/'replay.npz' if replay else root/'M1'/('day000.npz' if bad=='initial' else 'day001.npz')
        with np.load(filename) as arr:
            x=dict(arr)
        with np.load(initial) as f:
            mask=f['mask']
        if bad=='outside':
            x['E'][~mask]=1.e-10
        if bad=='initial':
            x['P'][mask]*=.99
        if bad=='oxygen':
            x['O'][mask]*=.95
        if bad=='factor':
            x['factors'][0,:,:]*=1.04
        if bad=='group':
            x['groups'][mask]=8
        np.savez(filename,**x)
    with pytest.raises(ValueError,match=reason):
        audit(*case,expected_days=2)
    assert not (out/'audit.json').exists()


def test_short_run_not_production(case):
    with pytest.raises(ValueError,match='duration'):
        audit(*case)
