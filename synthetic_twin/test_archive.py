import gzip
import json
import struct
import numpy as np
import pytest
import zarr
from synthetic_twin.archive import Bundle, verify_store, build, stress

def test_transport(tmp_path):
    a=Bundle(tmp_path/'example.gtv',tmp_path/'example.zarr')
    cube=np.arange(4096,dtype='<f4').reshape(16,16,16)
    a.add('fixture','Check','computed',[-7.5]*3,[0],['Reference'],
        {'brain':cube*0, 'E':cube, 'O':cube.astype('<f8')})
    a.finish()
    data=(tmp_path/'example.gtv').read_bytes()
    magic,size=struct.unpack('<4sI',data[:8])
    assert magic==b'GTV1'
    doc=json.loads(data[40:40+size])
    b=doc['blocks'][doc['sets'][0]['refs']['E'][0][0]]
    start=40+size+b['offset']
    assert gzip.decompress(data[start:start+b['length']])==cube.tobytes()
    assert verify_store(tmp_path/'example.zarr')>0
    path=next((tmp_path/'example.zarr').glob('**/c/0/0/0'))
    path.unlink()
    with pytest.raises(ValueError):
        verify_store(tmp_path/'example.zarr')

def test_incompatible_shape(tmp_path):
    a=Bundle(tmp_path/'bad.gtv')
    with pytest.raises(ValueError):
        a.add('test','Bad','computed',[0]*3,[0],['Reference'],
              {'brain':np.zeros((4,4,4)), 'P':np.zeros((3,4,4))})
