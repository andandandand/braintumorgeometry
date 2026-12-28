"""Export only the seed-0 synthetic phantom as a rotatable surface for the talk.

Run from split-loss with python -m shape_study.slides.synthetic OUTPUT.js.
For each direction from the center, find the 0.5 level set by bisection.
Radii are in hundredths of a mm, mean curvature in thousandths per mm.
"""
import json
from pathlib import Path
import sys
import numpy as np
from scipy.ndimage import map_coordinates, gaussian_filter, spline_filter
import torch

from shape_study.losses import mean_curvature, roughness_curve


def build():
    source = Path(__file__).resolve().parents[2] / "results/fields.npz"
    with np.load(source) as fields:
        field = fields["mirror_g"].astype(float)
    native = torch.from_numpy(field)[None,None]
    h = mean_curvature(native).numpy()[0,0]
    n,m = 160,90
    el,az = np.meshgrid(np.linspace(-np.pi/2,np.pi/2,m+1),
                        np.arange(n)*2*np.pi/n,indexing="ij")
    direction = np.stack((np.sin(el),np.cos(el)*np.sin(az),np.cos(el)*np.cos(az)))
    def coords(r):
        return 47.5 + direction*r
    result = dict(n=n,m=m,radii=[],roughness=roughness_curve(native).flatten().tolist())
    for s in (0,1,2,4):
        # A small blur on the unsmoothed visualization removes voxel aliasing.
        data = spline_filter(gaussian_filter(field,sigma=s or .65))
        lo,hi = np.full(el.shape,8.),np.full(el.shape,43.)
        for _ in range(15):
            mid = .5*(lo+hi)
            inside = map_coordinates(data,coords(mid),prefilter=False) >= .5
            lo,hi = np.where(inside,mid,lo),np.where(inside,hi,mid)
        result["radii"].append(np.rint(mid.ravel()*100).astype(int).tolist())
        if s == 0:
            result["curvature"] = np.rint(map_coordinates(h,coords(mid)).ravel()*1000).astype(int).tolist()
    return result


if __name__ == "__main__":
    data = build()
    Path(sys.argv[1]).write_text("window.phantom="+json.dumps(data,separators=(",",":"))+";\n")
