"""Rate matching in fixed strata using the global control's shuffled histories."""
import torch


def region_ids(start, diffusion, tissue):
    """IDs 1..8, low/high diffusivity within each initial density band. Zero is exterior."""
    ids = 1 + (diffusion >= .075).long()
    for level in (.02, .20, .50):
        ids += 2 * (start >= level).long()
    return ids * tissue


class RegionalMatch:
    """Compute one multiplier per coefficient, stratum, day and paired draw."""
    def __init__(self, start, d, tissue):
        self.ids = region_ids(start, d, tissue)
        parts = [torch.where(self.ids.flatten() == i)[0] for i in range(1, 9)]
        self.index = torch.cat(parts)
        self.lengths = [len(part) for part in parts]
        self.sizes = torch.tensor(self.lengths, device=d.device).clamp_min(1)
        self.rates, self.factors, self.changed, self.subcycles = [], [], [], []

    def sums(self, field):
        values = field.flatten().index_select(0, self.index)
        # Fixed-order reductions avoid nondeterministic scatter accumulation.
        return torch.stack([x.sum(dtype=torch.float64) for x in values.split(self.lengths)])

    def step(self, d, rho, bias, shuffled_bias, global_d, changed, scale):
        raw_d, raw_rho = d * (1 + shuffled_bias), rho * (1 - shuffled_bias)
        target = torch.stack((self.sums(d * (1 + bias)), self.sums(rho * (1 - bias))), 1)
        raw = torch.stack((self.sums(raw_d), self.sums(raw_rho)), 1)
        if ((raw == 0) & (target > 0)).any():
            raise ArithmeticError("Zero shuffled rate cannot match a positive regional target")
        ratios = torch.where(raw > 0, target / raw, 1.).float()
        # The zero row turns off both coefficients in the exterior.
        table = torch.cat((ratios.new_zeros((1, 2)), ratios), dim=0)
        factors = table.index_select(0, self.ids.flatten()).view(*d.shape, 2)
        matched_d = raw_d * factors[..., 0]
        matched_rho = raw_rho * factors[..., 1]
        # If rescaling raises D beyond the original bound, subdivide only the
        # explicit diffusion update. Keep reaction and CA update times common.
        cycles = max(1, int(torch.ceil(6 * scale * matched_d.max() / .95).item()))
        actual = torch.stack((self.sums(matched_d), self.sums(matched_rho)), 1)
        global_sums = torch.stack((self.sums(global_d), raw[:, 1]), 1)
        means = torch.stack((target, global_sums, actual), 2) / self.sizes[:, None, None]
        if not torch.allclose(means[:, :, 0], means[:, :, 2], rtol=1e-6, atol=1e-8):
            raise ArithmeticError("Realized coefficients do not match regional targets")
        self.rates.append(means.reshape(8, 6))
        self.factors.append(ratios.double())
        self.changed.append(self.sums(changed).long())
        self.subcycles.append(cycles)
        return matched_d, matched_rho, cycles

    def diagnostics(self, draws, days):
        def pack(records):
            return torch.stack(records).reshape(draws, days, 8, *records[0].shape[1:]).cpu().numpy()
        return dict(region_ids=self.ids.byte().cpu().numpy(), region_rates=pack(self.rates),
                    regional_subcycles=torch.tensor(self.subcycles).view(draws, days).numpy(),
                    region_factors=pack(self.factors), region_changed=pack(self.changed))
