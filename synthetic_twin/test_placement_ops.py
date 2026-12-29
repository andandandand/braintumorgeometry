"""Public irregular synthetic domains, no case files or study data."""
import numpy as np
import pytest
import torch
from scipy import ndimage

from synthetic_twin import num_fields, placement_ops as m, scale_ops


DEVICES = ['cpu'] + (['cuda'] if torch.cuda.is_available() else [])


def domain(n=6):
    z,y,x=np.indices((n,)*3)
    a = (x+y+z>2) & ((x-2)**2+(y-2)**2+(z-2)**2 <= 15)
    a[1,2,2]=False
    a[:4,:4,3]=False
    return torch.as_tensor(a)


def graph(mask):
    """Independent unweighted Neumann graph, tiny grids only."""
    indices=np.column_stack(np.where(mask.cpu().numpy()))
    adjacency=(np.abs(indices[:,None]-indices[None,:]).sum(2)==1).astype(float)
    return np.diag(adjacency.sum(1))-adjacency


@pytest.mark.parametrize('device',DEVICES)
def test_oxygen_compared_to_dense_reference(device):
    mask=domain().to(device)
    grid=m.MaskedGrid(mask)
    c=torch.rand((2,*mask.shape),generator=torch.Generator().manual_seed(7)).to(device)*mask
    p,i,n,v=.43*c,.2*c,.3*c,torch.full_like(c,.4)*mask
    o,info=grid.oxygen(p,i,n,v,tol=1.e-10)
    assert o.dtype==torch.float64 and torch.all(o[:,~mask]==0)
    assert info['residual_max']<=1.e-10 and info['integrated_balance_max']<=1.e-10
    for j in range(len(p)):
        reference,_=num_fields.oxygen(*(t[j].double().cpu() for t in (p,i,n,v)),grid.h,mask.cpu())
        torch.testing.assert_close(o[j].cpu(),reference,atol=2.e-8,rtol=0.)
    warm,recheck = grid.oxygen(p,i,n,v,initial=o,tol=1.e-10)
    assert recheck['iterations']==0 and torch.equal(o,warm)


@pytest.mark.parametrize('device',DEVICES)
def test_edema_irregular_graph_and_component_mass(device):
    mask=domain()
    mask[5,5,5]=True
    grid=m.MaskedGrid(mask.to(device),h=.75)
    x=torch.rand((3,*mask.shape),generator=torch.Generator().manual_seed(8))
    x[:,5,5,5]=0
    dt=.25
    result=grid.fluid(x.to(device),dt).cpu()
    L=graph(mask)
    expected=np.linalg.solve((1+dt*.25)*np.eye(len(L))+dt/.75**2*L,x[:,mask].numpy().T).T
    np.testing.assert_allclose(result[:,mask].numpy(),expected,rtol=0,atol=1e-6)
    assert torch.all(result[:,~mask]==0) and torch.all(result[:,5,5,5]==0)
    np.testing.assert_allclose(result.sum((1,2,3)),x[:,mask].sum(1)/(1+.25*dt),rtol=1e-6)


def test_empty_and_unsupported_component():
    with pytest.raises(ValueError):
        m.MaskedGrid(torch.zeros((3,3,3),dtype=torch.bool))
    mask=torch.zeros((3,3,3),dtype=torch.bool)
    mask[0,0,:]=True
    mask[-1,-1,-1]=True
    grid=m.MaskedGrid(mask)
    v=mask.float()[None]*.4
    z=torch.zeros_like(v)
    o,diag=grid.oxygen(z,z,z,v)
    torch.testing.assert_close(o[:,mask],torch.ones_like(o[:,mask]),rtol=0,atol=1.e-7)
    v[:,-1,-1,-1]=0.
    with pytest.raises(ValueError,match='supply'):
        grid.oxygen(z,z,z,v)


@pytest.mark.parametrize('device',DEVICES)
def test_masked_step_and_flux_against_small_grid(device):
    mask=domain().to(device)
    grid=m.MaskedGrid(mask)
    a=torch.rand((2,*mask.shape),generator=torch.Generator().manual_seed(11)).to(device)*mask
    p,i,n,e,v=a*.3,a*.22,a*.1,a*.35,torch.full_like(a,.4)*mask
    o,_=grid.oxygen(p,i,n,v)
    state=(p,i,n,e,o,v)
    rates=torch.stack([.1+0*a,.13+0*a],1)
    w=(a[0]<.35).float()*mask
    d=torch.where(a[0]>.4,.15,.05)
    result,book,info=m.advance(state,rates,grid,d,w,.25)
    assert all(torch.all(field[:,~mask]==0) for field in result)
    assert all(field.dtype==(torch.float64 if k==4 else torch.float32) for k,field in enumerate(result))
    for k in range(2):
        moved,outward,inward=num_fields.move(i[k],mask.float()-p[k]-i[k]-n[k],d*mask,w,1.,.25)
        assert abs(float(outward-book['outward_ml'][k]))<1e-9
        assert abs(float(inward-book['inward_ml'][k]))<1e-9
        old=(p[k]+i[k]).double()
        new=(result[0][k]+result[1][k]).double()
        flux=outward-inward+book['external_division_ml'][k]-book['external_death_ml'][k]
        assert abs(float(((new-old)*w).sum()/1000-flux))<1e-8
        delta=(new+result[2][k]-old-n[k]).sum()/1000
        assert abs(float(delta-book['division_ml'][k]+book['clearance_ml'][k]))<1e-8
    assert info['residual_max']<=1e-6


def test_complete_cube_matches_original_solver():
    grid=m.MaskedGrid(torch.ones(8,8,8,dtype=torch.bool))
    c=torch.rand((2,8,8,8),generator=torch.Generator().manual_seed(17))
    d=torch.where(c[0]>.5,.05,.15)
    w=(c[0]<.5).float()
    p,i,n,e,v=c*.3,c*.25,c*.1,c*.1,torch.full_like(c,.4)
    o,_=grid.oxygen(p,i,n,v)
    data=p,i,n,e,o,v
    rates=torch.stack((p*0+.05,p*0+.15),1)
    x,b,_=m.advance(data,rates,grid,d,w,.25)
    y,r,_=scale_ops.advance(data,rates,scale_ops.Grid(8,1.,'cpu'),d,w,.25)
    for a,z in zip(x,y):
        torch.testing.assert_close(a,z,rtol=0,atol=2.e-6)
    for key in r:
        torch.testing.assert_close(b[key],r[key],rtol=0,atol=1e-8)


def test_averages_and_residual_on_synthetic_lobed_mask():
    z,y,x=np.mgrid[-16:16,-16:16,-16:16]
    mask=((x/11)**2+(y/13)**2+(z/12)**2<1)&~((x>3)&(y>0)&(np.abs(z)<2))
    t=torch.tensor(mask)
    g=m.MaskedGrid(t)
    c=torch.from_numpy(.5*mask*np.exp(-((x-6)**2+y*y+z*z)/40)).float()[None]
    p,i,n,v=c*.75,c*.25,.3*c,.4*t[None]
    o,diag=g.oxygen(p,i,n,v)
    # Independent cell-centered no-flux stencil on irregular tissue.
    f=v.double()/(1+p.double()+i.double()+n.double())
    q=p.double()+.5*i.double()
    field=o[0].numpy()
    stencil=ndimage.generate_binary_structure(3,1).astype(float)
    lap=ndimage.convolve(field,stencil,mode='constant')-field*ndimage.convolve(mask.astype(float),stencil,mode='constant')
    net=(f*(1-o)-q*o/(.1+o))[0].numpy()
    assert np.linalg.norm((net+4*lap)[mask])/(float(f.norm()+q.norm())) < 1e-7
    assert np.all(field[~mask]==0)


def test_equilibrium_and_flow_reversal_with_missing_faces():
    mask=torch.tensor([[[True,True,False,True]]])
    grid=m.MaskedGrid(mask)
    # The isolated last voxel must never exchange with either endpoint.
    cells=torch.tensor([[.3,.3,.2],[.6,.1,.2],[.1,.6,.2]])
    d=torch.full((3,),.15)
    exterior=torch.tensor([0.,1.,0.])
    moved,outward,inward=grid._transport(cells,1-cells,d,exterior,.25)
    torch.testing.assert_close(moved[0],cells[0])
    torch.testing.assert_close(moved[:,-1],cells[:,-1])
    assert outward[0]==inward[0]==0.
    assert outward[1]==inward[2]>0.
    assert inward[1]==outward[2]==0.
    torch.testing.assert_close((moved-cells).sum(-1),torch.zeros(3),atol=1.e-7,rtol=0.)


def test_tissue_only_rate_means_and_invalid_candidate():
    mask=domain()
    grid=m.MaskedGrid(mask)
    z=torch.zeros((2,*mask.shape))
    v=.4*mask.expand_as(z)
    o,_=grid.oxygen(z,z,z,v)
    rates=torch.stack((.1*mask.expand_as(z),.15*mask.expand_as(z)),dim=1)
    args=(rates,grid,.15*mask,mask.float(),.25)
    state=(z,z,z,z,o,v)
    _,book,_=m.advance(state,*args,gamma=0.)
    for key,rate in [('integrated_mean_a',.1),('integrated_mean_b',.15)]:
        expected=torch.full((2,),rate*.25,dtype=torch.float64)
        torch.testing.assert_close(book[key],expected,atol=2.e-9,rtol=0.)
    for bad in (torch.inf,torch.nan,-.1):
        field=z.clone()
        field[:,mask]=bad
        with pytest.raises(ArithmeticError):
            m.advance((z,z,z,field,o,v),*args)
