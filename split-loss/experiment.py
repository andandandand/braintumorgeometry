"""Reproduce the controlled study. No downloads, model weights, or patient data."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from phantoms import (BOX_MM, KAPPA, compare, lobulated, objectives,
                      patches, spatial_summary, terminal_ridges)
from split_loss import SurfaceSplitLoss


def blend_fit(p, g, steps=25, method="split"):
    """Projected Adam on one mixing coefficient. Both endpoints are supplied."""
    a = p.new_tensor(.1, requires_grad=True)
    optimizer = torch.optim.Adam([a], lr=.06)
    fn = SurfaceSplitLoss()
    history = []
    for step in range(steps+1):
        optimizer.zero_grad(set_to_none=True)
        mixture = torch.lerp(p, g, a)
        if method == "split":
            value = fn(mixture, g)
        else:
            losses = objectives(mixture, g)[0]
            value = losses["count"] + losses["moments"]
        value.backward()
        history.append(dict(method=method, step=step, alpha=a.item(),
                            loss=value.item(), derivative=a.grad.item()))
        if step < steps:
            optimizer.step()
            with torch.no_grad():
                a.clamp_(0,1)
    return history


def grad_norms(p, g):
    p = p.detach().requires_grad_()
    losses = objectives(p,g)[0]
    return {key:torch.autograd.grad(value,p,retain_graph=True)[0].norm().item()
            for key, value in losses.items()}


def save_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def run(device, out, n):
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(0)
    out.mkdir(exist_ok=True, parents=True)
    report = dict(device=torch.cuda.get_device_name(device) if device=="cuda" else "CPU",
                  cuda=torch.version.cuda if device=="cuda" else None,
                  torch=torch.__version__, precision="float64", spacing_mm=[1,1,1],
                  box_sides_mm=BOX_MM, kappa=KAPPA, delta_per_mm=1e-4, eps=1e-6,
                  threshold=.5, cases={})
    print(report, flush=True)
    g = lobulated(0,device=device)
    matched = patches(device=device)
    blind = terminal_ridges(device=device)
    cases = dict(mirror=(g.flip(-1),g), caps=(matched.flip(-1),matched),
                 ridges=(blind.flip(-1),blind), smooth=(lobulated(0,amplitude=0,device=device),g),
                 eroded=(lobulated(0,offset=-3.,device=device),g), same=(g,g))
    arrays = {}
    for key, (pred, target) in cases.items():
        stats, maps, curves = compare(pred,target)
        stats["field_gradient_l2"] = grad_norms(pred,target)
        stats["prediction"] = spatial_summary(pred)
        stats["reference"] = spatial_summary(target)
        stats["descriptors_pred_ref"] = curves.tolist()
        assert stats["prediction"]["connected_components"] == stats["reference"]["connected_components"] == 1
        assert abs(SurfaceSplitLoss()(pred,target).item()-stats["split"]) < 1e-13
        report["cases"][key] = stats
        arrays[key+"_p"] = pred[0,0].float().cpu().numpy()
        arrays[key+"_g"] = target[0,0].float().cpu().numpy()
        for i, m in enumerate(maps):
            arrays[f"{key}_{i}"] = m[0,0].cpu().numpy()
        print(key,{k:stats[k] for k in ("count","moments","split","dice","field_gradient_l2")},flush=True)
    sweep = []
    for seed in range(n):
        target = lobulated(seed,device=device)
        assert spatial_summary(target)["connected_components"] == 1
        for kind, pred in [("mirror",target.flip(-1)),
                           ("smooth",lobulated(seed,amplitude=0,device=device))]:
            s = compare(pred,target)[0]
            sweep.append(dict(seed=seed,kind=kind,**{k:s[k] for k in
                ("count","moments","split","dice","mass_sort_max_mm2")}))
    for kind in ("mirror","smooth"):
        rows = [r for r in sweep if r["kind"]==kind]
        report[kind+"_sweep"] = dict(n=n)
        for k in ("count","moments","split","dice","mass_sort_max_mm2"):
            values = [r[k] for r in rows]
            report[kind+"_sweep"][k] = dict(min=min(values),median=float(np.median(values)),max=max(values))
        print(kind,report[kind+"_sweep"],flush=True)
    mirror = report["mirror_sweep"]
    assert mirror["mass_sort_max_mm2"]["max"] < 1e-9
    assert max(mirror[k]["max"] for k in ("count","moments")) < 1e-24
    assert mirror["split"]["min"]>1e-4
    assert min(report["smooth_sweep"][k]["min"] for k in ("count","moments","split")) > 0
    assert report["cases"]["ridges"]["split"] < 1e-13
    assert report["cases"]["caps"]["parent_max_mm2"][2] < 1e-9
    assert np.count_nonzero(arrays["caps_2"]>1e-11) == 2

    # Probe the entire path, with the exact same reference and grid on both ends.
    p = g.flip(-1)
    path = []
    with torch.no_grad():
        for i in range(51):
            losses = objectives(torch.lerp(p,g,i/50),g)[0]
            path.append(dict(alpha=i/50, **{k:v.item() for k,v in losses.items()}))
    fits = []
    report["fits"] = {}
    for method in ("global","split"):
        rows = blend_fit(p,g,method=method)
        fits.extend(rows)
        report["fits"][method] = [rows[0],rows[-1]]
        print(method,rows[0],rows[-1],flush=True)
    save_csv(out/"sweep.csv",sweep)
    save_csv(out/"path.csv",path)
    save_csv(out/"optimization.csv",fits)
    np.savez_compressed(out/"fields.npz",**arrays)
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    cli.add_argument("--out",type=Path,default=Path("results"))
    cli.add_argument("--seeds",type=int,default=24)
    args = cli.parse_args()
    if args.seeds<1:
        cli.error("--seeds must be positive")
    run(args.device,args.out,args.seeds)
