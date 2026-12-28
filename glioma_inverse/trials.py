"""Paired simulated observations from de-identified BraTS shape statistics."""
import json
from pathlib import Path
import numpy as np
import torch

from fisher import LEVELS, contours, radii, ratio, center_metric


def table_for(split, levels=LEVELS):
    # Independently integrated finer table for held-out cases.
    if split == "train":
        nx, nt, h = 41, 61, .10
    elif split == "validation":
        nx, nt, h = 65, 97, .075
    else:
        raise ValueError("Unsupported split")
    return torch.tensor(contours(np.linspace(1, 5, nx), np.linspace(6, 18, nt), h, levels),
                        dtype=torch.float32)


def draw(centers, metrics, table, seed):
    """Four accepted continuous parameter draws for each source geometry."""
    rng = torch.Generator().manual_seed(seed)
    n = len(centers)
    samples = torch.rand(n, 256, 2, generator=rng)
    length = 1.1*(4.4/1.1)**samples[:, :, 0]
    root_time = (8.5+6*samples[:, :, 1]).sqrt()
    params = torch.stack([length*root_time, root_time], -1)
    r = radii(params.flatten(0, 1), table).reshape(n, -1, 4)
    ext = torch.linalg.inv(metrics).diagonal(dim1=1, dim2=2).sqrt()
    max_radius = ((94-centers.abs())/ext).amin(1, keepdim=True)
    valid = (r[:, :, 2] >= 7) & (r[:, :, 3] < max_radius) & (r[:, :, 3] < 55)
    keep = valid.sum(1) >= 4
    first = valid & (valid.cumsum(1) <= 4) & keep[:, None]
    mu = torch.cat([params[first], centers[keep].repeat_interleave(4, 0)], 1)
    return mu, metrics[keep].repeat_interleave(4, 0), r[first]


def make_trials(folder):
    report = {}
    for split, seed in (("train", 831), ("validation", 947)):
        table = table_for(split)
        masks = np.load(folder / f"{split}.npy", mmap_mode="r")
        pairs = []
        for i in range(0, len(masks), 12):
            x = torch.tensor(masks[i:i+12], device="cuda", dtype=torch.float32)/27
            pairs.append(tuple(v.cpu() for v in center_metric(x)))
        centers, metrics = (torch.cat(t) for t in zip(*pairs))
        mu, metric, r = draw(centers, metrics, table, seed)
        q = ratio(mu)
        report[split] = dict(real=len(centers), source=len(mu)//4, simulated=len(mu),
                             min_q=float(q.min()), max_q=float(q.max()), median_q=float(q.median()))
        print(split, report[split], flush=True)
        torch.save(dict(mu=mu, metric=metric, r=r, table=table, real_metric=metrics),
                   folder / f"{split}.pt")
        if split == "train":
            train_table = table
            median = q.median()
        else:
            report["constant_mae_log"] = float((q/median).log().abs().mean())
            report["radius_table_mae_mm"] = float((radii(mu, train_table)-r).abs().mean())
            report["radius_table_max_mm"] = float((radii(mu, train_table)-r).abs().max())
    (folder / "design.json").write_text(json.dumps(report, indent=2)+"\n")
    print("Solver check", report["radius_table_mae_mm"], report["radius_table_max_mm"])


if __name__ == "__main__":
    make_trials(Path("/out"))
