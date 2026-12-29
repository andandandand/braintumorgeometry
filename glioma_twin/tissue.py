"""Lossless tissue indexing with a fused CUDA flux step and dense CA pooling."""
import ctypes
from functools import lru_cache
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import torch


@lru_cache(maxsize=1)
def _kernel():
    with TemporaryDirectory() as temp:
        path = str(Path(temp)/"tissue.so")
        subprocess.run(["nvcc", "-arch=native", "--shared", "-O3", "--fmad=false",
                        "--ftz=false", "--prec-div=true", "-Xcompiler", "-fPIC",
                        str(Path(__file__).with_suffix(".cu")), "-o", path], check=True)
        fn = ctypes.CDLL(path).step
    fn.argtypes = [ctypes.c_void_p]*5 + [ctypes.c_int, ctypes.c_float, ctypes.c_int, ctypes.c_void_p]
    fn.restype = ctypes.c_int
    return fn


class Tissue:
    def __init__(self, tissue, patches):
        self.shape = tissue.shape
        self.indices = tissue.flatten().nonzero().flatten()
        self.patches = patches
        self.width = patches.width
        self.active, self.tissue = patches.active, patches.tissue
        device = tissue.device
        n = len(self.indices)
        if 6*n >= 2**31:
            raise ValueError("Tissue grid exceeds int32 connectivity")
        row = torch.arange(n, device=device, dtype=torch.int32)
        grid = torch.full(self.shape, -1, device=device, dtype=torch.int32)
        grid.flatten().index_copy_(0, self.indices, row)
        pad = torch.nn.functional.pad(grid, (1,1,1,1,1,1), value=-1)
        z,y,x = torch.unravel_index(self.indices, self.shape)
        w = patches.width
        _,h,b = self.active.shape
        self.patch = ((z//w)*h+y//w)*b+x//w
        center = (z+1)*pad.stride(0)+(y+1)*pad.stride(1)+x+1
        ns=[]
        for stride in pad.stride():
            for offset in (stride, -stride):
                j = pad.flatten().index_select(0,center+offset)
                ns.append(torch.where(j<0,row,j))
        self.neighbor = torch.stack(ns)
        self.dense = torch.zeros(self.shape, device=device, dtype=torch.float32)
        self.kernel = _kernel() if device.type == "cuda" else None

    def take(self, array):
        return array.flatten().index_select(0,self.indices).view(1,1,-1)

    def unpack(self, array):
        dims = (*array.shape[:-3], *self.shape)
        result = array.new_zeros(dims)
        result.flatten(-3).index_copy_(-1,self.indices,array.flatten(-3))
        return result

    def switch(self, c, migrating, rng):
        self.dense.flatten().index_copy_(0,self.indices,c.flatten())
        return self.patches.switch(self.dense, migrating, rng)

    def expand(self, state):
        return state.flatten().float().index_select(0,self.patch).view(1,1,-1)

    @staticmethod
    def faces(d, scale):
        return d, scale

    def advance(self, c, faces, decay, steps, cycles=1):
        d, scale = faces
        if not isinstance(decay, torch.Tensor):
            decay = torch.full_like(d,decay)
        if not all(v.is_contiguous() and v.shape == (1,1,len(self.indices)) and
                   v.dtype == torch.float32 and v.device == self.indices.device for v in (c, d, decay)):
            raise ValueError("Invalid tissue vector")
        for _ in range(steps):
            for sub in range(cycles):
                react = sub == cycles-1
                if self.kernel is not None:
                    out = torch.empty_like(c)
                    status = self.kernel(c.data_ptr(),d.data_ptr(),self.neighbor.data_ptr(),
                                         decay.data_ptr(),out.data_ptr(),c.numel(),2*scale,
                                         int(react),torch.cuda.current_stream(c.device).cuda_stream)
                    if status:
                        raise RuntimeError(f"CUDA tissue update failed ({status})")
                    c = out
                else:
                    y = c.clone()
                    for face,j in enumerate(self.neighbor):
                        v,h = (a.index_select(-1,j) for a in (c,d))
                        lo,hi = (d,h) if face%2 == 0 else (h,d)
                        weight = 2*scale*lo*hi/(lo+hi).clamp_min(torch.finfo(d.dtype).tiny)
                        y = y+(v-c)*weight if face%2 == 0 else y-(c-v)*weight
                    c = y/(y+(1-y)*decay) if react else y
        return c
