"""Pair each automaton history with a spatially permuted copy.

The permutation is fixed for the whole run. Each receiving patch has the
same number of tissue voxels as the donor. Tissue diffusivity stays in place.
"""
import numpy as np
import torch


def permutation(patches, seed):
    """Return a destination-to-source index, leaving empty patches alone."""
    volumes = (patches.tissue * patches.width**3).round().long().flatten().cpu().numpy()
    rng = np.random.default_rng(seed)
    index = np.arange(len(volumes))
    for size in np.unique(volumes[volumes > 0]):
        group = np.flatnonzero(volumes == size)
        index[group] = rng.permutation(group)
    return torch.as_tensor(index, device=patches.tissue.device)


class ShuffledArm:
    def __init__(self, patches, seed, tissue, start, cutoff):
        self.index = permutation(patches, seed)
        self.patches = patches
        self.sizes = (patches.tissue * patches.width**3).round().long()
        self.tissue = tissue
        self.region = (start >= cutoff) & tissue
        self.rates, self.counts, self.region_rates = [], [], []

    def step(self, migrating, bias, d, rho, contrast, scale):
        """Return the coefficients used by the control, recording realized means."""
        moved = migrating.flatten()[self.index].view_as(migrating)
        shuffled_bias = (2 * self.patches.expand(moved) - 1) * contrast
        local_d, raw_d = d * (1 + bias), d * (1 + shuffled_bias)
        total = local_d.sum(dtype=torch.float64)
        raw = raw_d.sum(dtype=torch.float64)
        if raw == 0 and total != 0:
            raise ArithmeticError("Cannot match a positive diffusivity with a zero field")
        # A patch can have the same size but a different sum of baseline D.
        # Use a single multiplier, then audit the actual float32 coefficients.
        factor = (total / raw).float() if raw > 0 else d.new_tensor(1.)
        matched_d = raw_d * factor
        if 6 * scale * matched_d.max() > .950001:
            raise ArithmeticError("Rate correction exceeds the shared stability bound")
        local_rho = rho * (1 - bias)
        matched_rho = rho * (1 - shuffled_bias)
        fields = (local_d, matched_d, local_rho, matched_rho)
        def means(mask):
            n = mask.sum().clamp_min(1)
            return torch.stack([(a * mask).sum(dtype=torch.float64) / n for a in fields])
        rates = means(self.tissue)
        if not torch.allclose(rates[::2], rates[1::2], rtol=1e-6, atol=1e-8):
            raise ArithmeticError("Unequal tissue means after rate matching")
        self.rates.append(torch.cat((rates, factor.double().view(1))))
        self.region_rates.append(means(self.region))
        self.counts.append(torch.stack((migrating.sum(), moved.sum(),
                            (migrating * self.sizes).sum(), (moved * self.sizes).sum(),
                            (migrating ^ moved).sum())))
        return matched_d, shuffled_bias
