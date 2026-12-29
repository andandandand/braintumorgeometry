"""Small public fixtures for the private case workflow."""
import json
import numpy as np
import pytest


def source(tmp_path):
    p=tmp_path/'case.npz'
    m=np.zeros((15,18,19),bool)
    m[2:12,3:14,4:15]=True
    m[2:5,3:6,4:7]=False
    a=np.zeros(m.shape,'u1')
    a[6:9,7:12,7:11]=2
    a[7:9,8:11,8:11]=3
    a[7,9,9]=1
    c=np.array([0,.025,.18,.8],'f4')[a]
    c[5,7,9]=.05
    values=dict(brain=m.astype('f4')*.8,labels=a,c0=c,mask=m,diffusion=m.astype('f4')*.1,
                spacing=np.float32(1))
    np.savez(p,**values)
    affine=np.eye(4);affine[:3,3]=[-19,14,7]
    doc=dict(private=True,split='train',coverage=1.,shape_zyx=list(a.shape),
             affine_xyz_to_ras_mm=affine.tolist(),translation_zyx_mm=[4,-2,3],
             brain_ml=int(m.sum())/1000,label_voxels_123=np.bincount(a.ravel())[1:].tolist())
    p.with_suffix('.qc.json').write_text(json.dumps(doc))
    return p,values


def test_registration(tmp_path):
    from synthetic_twin.placement_input import verify
    p,v=source(tmp_path)
    data=verify(p,p,side=12)
    start=data['start_zyx']
    assert np.array_equal(data['origin_xyz'],start[::-1]+[-19,14,7])
    assert np.array_equal(data['labels'],v['labels'][tuple(slice(i,i+12) for i in start)])
    np.testing.assert_allclose(data['P']+data['I'],v['c0'][tuple(slice(i,i+12) for i in start)])
    assert np.all(data['V'][~data['mask']]==0)
    assert np.all(data['E'][data['labels']==2]==1)
    assert np.all(data['N'][data['labels']==1]>.8)
    with pytest.raises(ValueError):
        verify(p,p,side=8)
    bad=tmp_path/'bad.npz'
    bad.with_suffix('.qc.json').write_text(p.with_suffix('.qc.json').read_text())
    v['labels']=np.roll(v['labels'],1,0)
    np.savez(bad,**v)
    with pytest.raises(ValueError):
        verify(p,bad,side=12)
    doc=json.loads(p.with_suffix('.qc.json').read_text())
    doc['affine_xyz_to_ras_mm'][0][0]=-1
    p.with_suffix('.qc.json').write_text(json.dumps(doc))
    with pytest.raises(ValueError):
        verify(p,p,side=12)


def test_masked_rate_matching(tmp_path):
    import torch
    from synthetic_twin.placement_controls import PatchControls
    from synthetic_twin.placement_input import verify
    p,_=source(tmp_path)
    a=verify(p,p,side=12)
    m=torch.tensor(a['mask'])
    s=tuple(torch.tensor(a[k]) for k in ('P','I','N','E'))+(m.double(),torch.tensor(a['V']))
    groups=m.long()+(s[0]>.05).long()
    c=PatchControls(groups,torch.tensor(a['labels'])>0,3,42)
    rates,info=c.rates(0,s)
    assert rates.shape==(4,2,12,12,12) and (rates[:,:,~m]==0).all()
    assert info['max_error']<2e-7
    torch.testing.assert_close(rates[1,:,m].mean(-1),rates[2,:,m].mean(-1))
    for g in (1,2):
        torch.testing.assert_close(rates[1,:,groups==g].mean(-1),rates[3,:,groups==g].mean(-1))
    c=PatchControls(groups,torch.tensor(a['labels'])>0,3,42,contrast=0.)
    rates,_=c.rates(0,s)
    assert torch.equal(rates[0].expand_as(rates),rates)


def test_closed_run_and_replay(tmp_path):
    from synthetic_twin.placement_input import verify
    from synthetic_twin.placement_run import run
    p,_=source(tmp_path)
    data=verify(p,p,side=12)
    initial=tmp_path/'initial.npz'
    np.savez(initial,**data)
    a=run(initial,tmp_path/'a',seed=42,days=2,device='cpu',contrast=0.)
    assert a['delta_external_ml']==0.
    with np.load(tmp_path/'a/M2/day002.npz') as state:
        for field in 'PINEOV':
            assert not state[field][~data['mask']].any()
        assert state['O'].dtype==np.float64
    for target,paired in [('b',False),('c',True)]:
        run(initial,tmp_path/target,seed=43,days=2,device='cpu',paired=paired)
    def read(target):
        return json.loads((tmp_path/target/'daily.jsonl').read_text().splitlines()[-1])
    b,c=read('b'),read('c')
    for arm in ('M2','M3','M4'):
        # A change in the batch length can change the last bits of a reduction.
        for key,v in b['arms'][arm].items():
            assert c['arms'][arm][key]==pytest.approx(v,rel=1.e-7,abs=1.e-10)
    assert not (tmp_path/'c/M2').exists()
    assert c['step']['residual_max']<1e-6


def test_paired_bundle_registration(tmp_path):
    from synthetic_twin.placement_input import verify
    from synthetic_twin.placement_run import run
    from synthetic_twin.placement_bundle import pack
    from synthetic_twin.evolution import read_fields
    p,_=source(tmp_path)
    data=verify(p,p,side=12)
    initial=tmp_path/'initial.npz'
    np.savez(initial,**data)
    root=tmp_path/'main'
    run(initial,root,days=2,device='cpu')
    bundle=tmp_path/'paired.gtv'
    pack(initial,root,bundle,[0,1,2])
    s,fields=read_fields(bundle,'M4',2)
    assert s['days']==[0,1,2] and s['origin']==data['origin_xyz'].tolist()
    with np.load(root/'M4/day002.npz') as raw:
        for key in 'PINEOV':
            np.testing.assert_array_equal(raw[key],fields[key])
    for j,name in enumerate(('Core','Peritumoral','Enhancing'),1):
        point=s['landmarks'][name]
        idx=(np.array(point)-data['origin_xyz']).astype(int)
        assert fields['labels'][tuple(idx[::-1])]==j
    with pytest.raises(ValueError):
        pack(initial,root,tmp_path/'broken.gtv',[0,0,2])


def test_paired_statistics_and_report():
    from synthetic_twin.placement_report import statistics, page
    draws=[dict(seed=j,delta_external_ml=(j-45)/1000,delta_020_ml=-.001,
                delta_030_ml=0 if j==49 else .002) for j in range(42,50)]
    stats=statistics(draws)
    assert stats['positive']==4 and stats['negative']==3 and stats['ties']==1
    assert stats['reversals']==7
    with pytest.raises(ValueError):
        statistics([*draws[:-1],draws[0]])
    with pytest.raises(ValueError):
        statistics(draws[:5])
    rows=[dict(day=j,arms={a:dict(viable_ml=1+j*.01,E_integral=2-j*.02,N_ml=.3+j*.003,
            external_change_ml=.1*j,volume_020_ml=4.,volume_030_ml=3.) for a in ('M1','M2','M3','M4')},
            delta_external_ml=0.) for j in range(57)]
    html=page(rows,draws,stats,dict(wall_seconds=1.,peak_cuda_bytes=20000000),
              dict(maximum_oxygen_residual=1e-8,maximum_balance_residual=1e-8,maximum_external_residual=1e-9))
    assert 'Weekly.html' in html and 'PlacementViewer.html' in html and 'https:' not in html
    assert html.count('<svg')==4 and '1.560' in html


def test_full_browser_and_legacy_comparison(tmp_path):
    from synthetic_twin.placement_verify import legacy
    p,v=source(tmp_path)
    path=tmp_path/'legacy.npz'
    history={'days':np.array([0,7,14,28,56])}
    for key in ('fk','hybrid','randomized','regional'):
        history[key]=np.repeat(v['c0'][None],5,axis=0)
    np.savez(path,**v,**history)
    assert legacy(p,path)==20
    history['hybrid'][-1,0,0,0]=1.
    np.savez(path,**v,**history)
    with pytest.raises(ValueError):
        legacy(p,path)


def test_native_texture_readback(tmp_path):
    from synthetic_twin.placement_native import atlas
    from synthetic_twin.placement_verify import pixels
    a=np.zeros((160,160,160,3),'f4')
    a[6,32,73]=[.7,.4,.8]
    a[159,39,10]=[.8,.02,.1]
    out=tmp_path/'texture.png'
    atlas(out,a)
    np.testing.assert_array_equal(pixels(out.read_bytes()),np.rint(a*65535).astype('u2'))
    with pytest.raises(ValueError):
        pixels(b'bad')
