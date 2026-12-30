"""Rebuild MNI reference layers. Requires numpy, nibabel, scipy and scikit-image."""
from pathlib import Path
import zlib,struct,hashlib,subprocess
import nibabel as nib
import numpy as np
from scipy import ndimage as ndi
from skimage.measure import marching_cubes
root=Path(__file__).resolve().parents[1]
src=root/'.build'
src.mkdir(exist_ok=True)
def load(k,sha):
    path=src/(k+'.nii.gz')
    if not path.exists():
        url=f'https://raw.githubusercontent.com/nilearn/nilearn/main/nilearn/datasets/data/mni_icbm152_{k}_tal_nlin_sym_09a_converted.nii.gz'
        subprocess.run(['curl','-fsSL',url,'-o',str(path)],check=True)
    assert hashlib.sha256(path.read_bytes()).hexdigest()==sha
    im=nib.load(path)
    assert np.allclose(im.affine[:3,3],[-98,-134,-72]) and np.allclose(im.affine[:3,:3],np.eye(3))
    return np.asarray(im.dataobj,dtype=np.float32)[14:182,14:218,4:164]
def write(name,data):
    b=zlib.compress(data,9)
    (root/'assets'/(name+'.zlib')).write_bytes(b)
    print(name,len(data),len(b),flush=True)
t=load('t1','421a10e872fd6cadae7f61d358dffbcc1795a497d61ee76c5dda2503e1a1e9e6')
g=load('gm','97a5ca69bd24db37a9cb7b32525e1733a209af904129bf1cd36da06d24243bed')
w=load('wm','382d92812de4744f9c86c7a0e4f680dc317a0a50e4da1f0153618a6798c7b7db')
write('volume',np.uint8(t).tobytes('F')+np.uint8(w[::2,::2,::2]).tobytes('F')+np.uint8(g[::2,::2,::2]).tobytes('F'))
def mesh(name,field,iso,step):
    # A small blur suppresses isolated voxels prior to surface extraction.
    grid=ndi.gaussian_filter(field,.94)
    mask,n=ndi.label(grid>=iso)
    grid[(mask>0)&(mask!=np.argmax(np.bincount(mask.ravel())[1:])+1)]=0
    v,f,norm,_=marching_cubes(grid,iso,step_size=step,allow_degenerate=False)
    # Smooth coordinates locally, retaining the gyri. Use the same relaxation for normals.
    from scipy.sparse import coo_matrix
    adj=coo_matrix((np.ones(f.size,dtype=np.float32),(f.ravel(),np.roll(f,1,1).ravel())),shape=(len(v),len(v))).tocsr()
    adj=adj+adj.T
    count=np.asarray(adj.sum(axis=1)).clip(min=1)
    for i in range(3):
        v=.69*v+.31*(adj@v/count)
        norm=.55*norm+.45*(adj@norm/count)
    norm/=np.linalg.norm(norm,axis=1,keepdims=True).clip(min=.001)
    ao=ndi.map_coordinates(ndi.gaussian_filter((grid>=iso).astype('f'),5),v.T,order=1)
    v+=np.array([-84,-120,-68])
    print(name,len(v),len(f),v.min(0),v.max(0),np.mean(np.sum((v-[0,-19,9])*norm,axis=1)))
    data=struct.pack('<II',len(v),f.size)
    data+=np.int16(np.rint(v*100)).T.copy().tobytes()
    data+=np.int8(norm*126).T.copy().tobytes()+np.uint8(ao*255).tobytes()
    data+=np.diff(f.astype('<i4').ravel(),prepend=np.int32(0)).astype('<i4').tobytes()
    write(name,data)
mesh('cortex',np.minimum(g+w,255),120,2)
mesh('white',w,120,2)
mesh('gray',g,117,2)
mesh('preview',np.minimum(g+w,255),120,3)
x,y,z=np.ogrid[-84:84,-120:84,-68:92]
cav=(t<125)&(t>0)&((g+w)<68)&((x/29)**2+((y+15)/44)**2+((z-12)/17)**2<1)
cav=ndi.binary_closing(cav,iterations=2)
mesh('ventricles',cav.astype('f'),.43,1)
