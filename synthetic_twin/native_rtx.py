"""Omniverse-specific VDB texture probe, separate from the UsdVol interchange stage.

The MDL non-uniform volume API requires a box defining the texture domain.
There are no surface renderings of anatomy or pathology. A visible box, a
blank frame, or an image independent of the VDB cannot demonstrate support.
"""
import argparse
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, UsdGeom, UsdShade

if __package__:
    from .native import TIMELINES, configure_stage, set_files
else:
    from native import TIMELINES, configure_stage, set_files


def write_probe(source, root, layers):
    stage = configure_stage(root / "rtx.usda")
    colors = {"brain": (.9, .92, 1), "N": (.6, .1, .9), "M2_E": (1., .72, .03)}
    scales = {"brain": 1.5, "N": 300., "M2_E": 115.}
    with np.load(source, allow_pickle=False) as data:
        for name in layers:
            keys = TIMELINES[name]
            indices = np.argwhere(data[keys[0]] != 0)[:, ::-1]
            lo, hi = indices.min(0) - 32, indices.max(0) - 31
            # Map the texture's active voxel bounding box into world mm.
            path = "/World/" + name
            cube = UsdGeom.Cube.Define(stage, path)
            cube.CreateSizeAttr(1)
            cube.AddTranslateOp().Set(Gf.Vec3d(*((lo + hi) / 2)))
            cube.AddScaleOp().Set(Gf.Vec3f(*(hi - lo).astype(float).tolist()))
            types = Sdf.ValueTypeNames
            UsdGeom.PrimvarsAPI(cube).CreatePrimvar(
                "isVolume", types.Bool, UsdGeom.Tokens.constant).Set(True)
            mat = UsdShade.Material.Define(stage, path + "/Material")
            shader = UsdShade.Shader.Define(stage, path + "/Material/Shader")
            shader.SetSourceAsset(Sdf.AssetPath("OmniVolumeDensity.mdl"), "mdl")
            shader.SetSourceAssetSubIdentifier("OmniVolumeDensity", "mdl")
            out = shader.CreateOutput("out", types.Token)
            mat.CreateVolumeOutput("mdl").ConnectToSource(out)
            mat.CreateSurfaceOutput("mdl").ConnectToSource(out)
            shader.CreateInput("volume_albedo", types.Color3f).Set(Gf.Vec3f(*colors[name]))
            shader.CreateInput("volume_density_scale", types.Float).Set(scales[name])
            tex = shader.CreateInput("volume_density_texture", types.Asset)
            set_files(tex.GetAttr(), keys)
            UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(mat)
    stage.GetRootLayer().Save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("--layers", nargs="+", choices=("brain", "N", "M2_E"),
                        default=("brain", "N", "M2_E"))
    args = parser.parse_args()
    write_probe(args.source, args.root, args.layers)
