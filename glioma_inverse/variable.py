"""Second observation protocol. Keep each simulated field, change its visibility cutoffs."""
from pathlib import Path
import json
import numpy as np
import torch

from fisher import radii
from trials import table_for


def thresholds(n, seed):
    sample = torch.rand(n, 2, generator=torch.Generator().manual_seed(seed))
    return torch.tensor([.50, .05]) + sample*torch.tensor([.35, .45])


def sampled_radii(grid, cutoffs):
    pos = ((cutoffs-.05)/.025).clamp(0, 32)
    left = pos.long().clamp_max(31)
    return torch.lerp(grid.gather(1, left), grid.gather(1, left+1), pos-left)


def create(folder):
    target = folder / "variable"
    target.mkdir(exist_ok=True)
    stats = {}
    for split, seed in (("train", 1904), ("validation", 1905)):
        sim = torch.load(folder / f"{split}.pt", weights_only=True, map_location="cpu")
        tab = table_for(split, np.linspace(.05, .85, 33))
        levels = thresholds(len(sim["mu"]), seed)
        obs = sampled_radii(radii(sim["mu"], tab), levels)
        assert torch.all(obs[:, 0] > 0) and torch.all(obs[:, 0] < obs[:, 1])
        half = torch.linalg.inv(sim["metric"]).diagonal(dim1=1, dim2=2).sqrt()
        extent = sim["mu"][:, 2:].abs()+half*obs[:, 1:]
        stats[split] = dict(min_core_mm=float(obs[:, 0].min()),
                            crosses_box=int((extent > 96).any(1).sum()), cases=len(obs))
        sim["input_r"] = obs
        sim["cutoffs"] = levels
        torch.save(sim, target / f"{split}.pt")
        print(split, stats[split], flush=True)
    (target / "protocol.json").write_text(json.dumps(stats, indent=2)+"\n")


if __name__ == "__main__":
    create(Path("/out"))
