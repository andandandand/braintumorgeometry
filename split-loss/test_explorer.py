"""Lossless slice export and matched controls for the heatmap."""
import base64

import numpy as np


def test_slice_roundtrip():
    from build_explorer import pack
    a = np.zeros((96,96,96),dtype=np.float32)
    a[0,0,0] = 1.
    a[50,10,5:14] = .7
    a[50,10,18:25] = .8
    a[-1,-1,-1] = .5
    b = np.zeros_like(a,dtype=bool)
    runs = np.frombuffer(base64.b64decode(pack(a)),dtype=np.uint8).reshape(-1,4)
    for z,y,lo,hi in runs:
        b[z,y,lo:hi] = True
    assert np.array_equal(b,a>=.5)
