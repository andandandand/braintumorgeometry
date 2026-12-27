"""Whole-tumor BraTS mask study. Each input stays on the acquisition grid."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy import ndimage as ndi
import torch

from split_loss import box_pyramid, split_maps, surface_area

SIZE = 192
LEVELS = 6
AXES = ("SI", "AP", "LR")  # NumPy axes after NIfTI x,y,z -> z,y,x
STEPS = (1, 2, 4)
OFFSETS = ((0, 0, 0), (3, -5, 7))
SCORE_KEYS = ("count", "moments", "split", "aligned")


def embed(mask, size=SIZE):
    """Place one tight bounding box at the center, with zero exterior."""
    box = ndi.find_objects(mask.astype(np.uint8), max_label=1)[0]
    if box is None:
        raise ValueError("empty whole-tumor mask")
    small = mask[box]
    pad = [(size-s)//2 for s in small.shape]
    if min(pad) < 14:
        raise ValueError("insufficient margin for the fixed grid and perturbations")
    return np.pad(small, [(a, size-s-a) for a, s in zip(pad, small.shape)])


def shift(mask, offsets):
    """Integer translation in voxel space with zero exterior, never wrapping."""
    src, dst = [], []
    for n, k in zip(mask.shape, offsets):
        src.append(slice(max(0, -k), min(n, n-k)))
        dst.append(slice(max(0, k), min(n, n+k)))
    out = np.zeros_like(mask)
    out[tuple(dst)] = mask[tuple(src)]
    if out.sum() != mask.sum():
        raise ValueError("nonzero material would be cropped")
    return out


def _rank_points(mask, depth, anchor, budget):
    # A nearby voxel is preferred. The second term discourages deep cuts.
    candidates = np.argwhere(mask & (depth <= 12))
    if len(candidates) < budget:
        raise ValueError("too few candidate voxels for the matched perturbation")
    score = ((candidates-anchor)**2).sum(1) + 2*depth[tuple(candidates.T)]**2
    return candidates[np.argsort(score, kind="stable")[:budget]]


def perturbations(g):
    """Six controls and nine paired rigid/focal alterations of one binary mask."""
    box = ndi.find_objects(g.astype(np.uint8), max_label=1)[0]
    roi = tuple(slice(s.start-13, s.stop+13) for s in box)
    a = g[roi]
    inside, outside = ndi.distance_transform_edt(a), ndi.distance_transform_edt(~a)
    def full(crop):
        out = np.zeros_like(g)
        out[roi] = crop
        return out
    eroded = full(inside > 2)
    result = dict(identity=g, mirror=g[:,:,::-1], erode=eroded,
                  erode_mirror=eroded[:,:,::-1], dilate=full(outside <= 2),
                  smooth=full(ndi.gaussian_filter(a.astype(np.float32), 2) >= .5))
    # Opposite anchors along each axis. Reward extent, penalize off-axis outliers.
    surface = np.argwhere(inside == 1)
    centered = surface - np.argwhere(a).mean(0)
    for axis, name in enumerate(AXES):
        amounts = []
        for mm in STEPS:
            vector = [0,0,0]
            vector[axis] = mm
            p = shift(g, vector)
            result[f"shift_{name}_{mm}"] = p
            amounts.append(int((g & ~p).sum()))
        lateral = (np.delete(centered, axis, axis=1)**2).sum(1)
        high = surface[(centered[:,axis] - .02*lateral).argmax()]
        low = surface[(-centered[:,axis] - .02*lateral).argmax()]
        add = _rank_points(~a, outside, high, max(amounts))
        remove = _rank_points(a, inside, low, max(amounts))
        for mm, count in zip(STEPS, amounts):
            v = a.copy()
            v[tuple(add[:count].T)] = True
            v[tuple(remove[:count].T)] = False
            if (v ^ a).sum() != 2*count or v.sum() != a.sum():
                raise RuntimeError("paired volume or changed-voxel budget mismatch")
            result[f"focal_{name}_{mm}"] = full(v)
    return result


class Projection(NamedTuple):
    field: torch.Tensor
    grids: list
    descriptors: torch.Tensor


def project(mask, device, levels=LEVELS):
    f = torch.as_tensor(np.ascontiguousarray(mask), device=device, dtype=torch.float64)[None,None]
    grids = box_pyramid(surface_area(f), levels)
    descriptors = []
    for m in grids[1:]:
        mu = m/grids[0]
        side = f.shape[-1] // m.shape[-1]
        descriptors.append(torch.stack([(-torch.expm1(-m/(.5*side**2))).sum(),
                                         mu.square().sum(), mu.pow(3).sum()]))
    return Projection(f, grids, torch.stack(descriptors))


def compare(p, g, capture=None, check_sorted=True):
    """Compute all scores on identical surface grids. No per-method tuning."""
    err = (p.descriptors.log()-g.descriptors.log()).abs()
    hub = torch.where(err < 1, .5*err.square(), err-.5)
    energy = split_maps(p.grids, g.grids)
    by_level = torch.stack([x.sum() for x in energy])
    l1 = torch.stack([(a/p.grids[0]-b/g.grids[0]).abs().sum()
                      for a,b in zip(p.grids[1:],g.grids[1:])])
    mismatch = p.field != g.field
    changed = mismatch.sum()
    volume = p.field.sum()
    last = energy[-1][0,0]
    n = last.shape[0]
    h = mismatch.shape[-1]//n
    hits = mismatch.reshape(n,h,n,h,n,h).any((1,3,5))
    overlap = (last*hits).sum()/last.sum().clamp_min(1e-14)
    if capture is not None:
        capture["heat"] = last.cpu().numpy()
    sorted_gap = p.field.new_zeros(())
    if check_sorted:
        sorted_gap = torch.stack([(a.flatten().sort().values-b.flatten().sort().values).abs().max()
                                  for a,b in zip(p.grids,g.grids)]).max()
    scores = dict(count=hub[:,0].mean(), moments=hub[:,1:].mean(),
                  split=by_level.mean(), aligned=l1.mean(), dice=1-changed/(volume+g.field.sum()),
                  change=changed, volume=volume, overlap_energy=overlap,
                  affected_boxes=hits.sum(), peak_hit=hits.flatten()[last.argmax()],
                  sorted_gap=sorted_gap, max_log_count=err[:,0].max(), max_log_moment=err[:,1:].max())
    scores.update({f"k{i}":v for i,v in enumerate(by_level)})
    values = torch.stack(list(scores.values())).tolist()
    if not np.isfinite(values).all():
        raise ValueError("invalid score or vanished mask")
    row = dict(zip(scores,values))
    if not check_sorted:
        row["sorted_gap"] = None
    if row["change"]==0 or by_level[-1].item()<1e-14:
        row["overlap_energy"] = row["peak_hit"] = None
    return row


def load_masks(folder):
    import nibabel as nib
    manifest = json.loads((folder/"manifest.json").read_text())
    subjects = set()
    for case in manifest["cases"]:
        key = case["case_id"].rsplit("-",1)[0]
        if key in subjects:
            raise ValueError("repeated subject")
        subjects.add(key)
        rec, = [v for v in case["files"] if v["modality"]=="seg"]
        path = folder / rec["path"]
        if hashlib.sha256(path.read_bytes()).hexdigest()!=rec["sha256"]:
            raise ValueError("input mask checksum changed")
        im = nib.load(path)
        # Reorientation permutes/reverses axes without interpolation.
        im = nib.as_closest_canonical(im)
        if not np.allclose(im.header.get_zooms(), (1,1,1)):
            raise ValueError("expected isotropic 1 mm inputs")
        a = np.asanyarray(im.dataobj)
        if not np.isin(a,[0,1,2,3]).all():
            raise ValueError("unexpected label set")
        yield embed((a>0).transpose(2,1,0))


@torch.no_grad()
def run(folder, out, device, limit=None):
    out.mkdir(parents=True,exist_ok=True)
    records = []
    torch.use_deterministic_algorithms(True)
    info = dict(device=torch.cuda.get_device_name() if device=="cuda" else "CPU",
                torch=torch.__version__,cuda=torch.version.cuda,offsets_zyx=OFFSETS,
                side_mm=SIZE,levels=LEVELS)
    print(info,flush=True)
    for idx, ref in enumerate(load_masks(folder),1):
        variants = perturbations(ref)
        # Keep a few pairs and 6 mm parent maps locally for the private figure.
        samples = {}
        for origin, delta in enumerate(OFFSETS):
            g = project(shift(ref,delta),device)
            for name, mask in variants.items():
                p = g if name=="identity" else project(shift(mask,delta),device)
                keep = origin==0 and name in ("mirror","shift_LR_2","focal_LR_2","smooth","erode","erode_mirror")
                saved = {} if keep else None
                scores = compare(p,g,saved,check_sorted=(name=="mirror" and origin==0))
                row = dict(subject=idx,origin=origin,variant=name,**scores)
                records.append(row)
                if keep:
                    samples[name] = np.packbits(mask)
                    samples[name+"_heat"] = saved["heat"]
                if name=="identity" and max(scores[k] for k in SCORE_KEYS)>1e-12:
                    raise RuntimeError("identity check failed")
                if name=="mirror" and origin==0:
                    if scores["sorted_gap"]>1e-8 or max(scores["count"],scores["moments"])>1e-22:
                        raise RuntimeError("mirror invariant failed")
        np.savez_compressed(out/f"example_{idx:02d}.npz",ref=np.packbits(ref),**samples)
        print(f"Finished subject {idx:02d}, {len(records)} comparisons",flush=True)
        if limit and idx>=limit:
            break
    if len(records)!=48*(limit or 20):
        raise RuntimeError("unexpected number of masks or variants")
    with (out/"scores.csv").open("w",newline="") as fp:
        w=csv.DictWriter(fp,fieldnames=records[0].keys())
        w.writeheader()
        w.writerows(records)
    (out/"environment.json").write_text(json.dumps(info,indent=2)+"\n")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--device",default="cuda",choices=["cuda","cpu"])
    cli.add_argument("--limit",type=int)
    args=cli.parse_args()
    run(args.data,args.out,args.device,args.limit)
