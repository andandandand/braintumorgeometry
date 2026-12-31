"""Matched tissue-aware Fisher–KPP and patch automaton scenarios on a ZYX grid.

Only the finite-volume PDE transports or grows viable mass. Rates and the 0.2
contour are illustrative. No calendar-time forecast is inferred from a scan.
"""
import argparse
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch
import torch.nn.functional as F

DAYS = (0, 7, 14, 28, 56)
CUTOFF = 0.2
SENSITIVITY = (.1, .2, .3, .5)


def _pairs(a):
    """Pairs of adjacent views. No faces connect opposite ends of an axis."""
    for axis in range(3):
        length = a.shape[axis] - 1
        yield a.narrow(axis, 0, length), a.narrow(axis, 1, length)


def _faces(d, dt_over_dx2):
    # Harmonic conductivity at jumps, vanishing on either side of excluded tissue.
    return [2 * dt_over_dx2 * lo * hi / (lo + hi).clamp_min(torch.finfo(d.dtype).tiny)
            for lo, hi in _pairs(d)]


def _advance(c, faces, decay, substeps, diffusion_substeps=1):
    for _ in range(substeps):
        for _ in range(diffusion_substeps):
            updated = c.clone()
            for (lo, hi), (left, right), weight in zip(_pairs(c), _pairs(updated), faces):
                flux = (hi - lo) * weight
                left.add_(flux)
                right.sub_(flux)
            c = updated
        # Exact logistic reaction with the coefficients frozen for one PDE step.
        c = updated / (updated + (1 - updated) * decay)
    return c


def _neighbor_sum(x):
    total = torch.zeros_like(x)
    for (lo, hi), (left, right) in zip(_pairs(x), _pairs(total)):
        left.add_(hi)
        right.add_(lo)
    return total


class _Patches:
    """One regime per fixed-size tissue patch. Partial patches ignore empty voxels."""

    def __init__(self, mask, width):
        self.width = width
        self.crop = tuple(slice(0, n) for n in mask.shape)
        self.padding = tuple(v for n in reversed(mask.shape) for v in (0, -n % width))
        self.tissue = self.pool(mask.float())
        self.active = self.tissue > 0
        self.degree = _neighbor_sum(self.active.float())

    def pool(self, a):
        return F.avg_pool3d(F.pad(a, self.padding)[None], self.width)[0]

    def switch(self, c, migrating, rng):
        # A crowded proliferating patch favors migration, a sparse migratory
        # patch favors proliferation. Opposite neighbors encourage alignment.
        occupancy = self.pool(c) / self.tissue.clamp_min(1 / self.width**3)
        count = _neighbor_sum(migrating.float())
        opposite = torch.where(migrating, self.degree - count, count) / self.degree.clamp_min(1)
        stimulus = torch.where(migrating, 1 - occupancy, occupancy)
        rate = 0.035 + 0.15 * stimulus + 0.10 * opposite  # 1/day, hypothetical
        draws = torch.rand(rate.shape, device=c.device, generator=rng)
        # Synchronous update for one day, independent of PDE substepping.
        return (migrating ^ (draws < -torch.expm1(-rate))) & self.active

    def expand(self, state):
        return F.interpolate(state[None, None].float(), scale_factor=self.width,
                             mode="nearest")[0, 0][self.crop]


@torch.inference_mode()
def simulate(c0, diffusion, mask, spacing, *, device="cpu", days=DAYS,
             rho=0.025, contrast=0.5, patch_mm=4., seed=42, ensemble=3, shuffle_seed=None,
             regional=False, time_refinement=1, tissue_only=False, retain_tissue_vectors=False):
    """Return NumPy trajectories and ensemble summaries. The first draw is retained.

    With tissue_only and retain_tissue_vectors, trajectory frames have shape
    (1, 1, N) in mask.ravel() order. This avoids allocating a full grid for
    every day of a dense time series. The default output remains ZYX.
    """
    if retain_tissue_vectors and not tissue_only:
        raise ValueError("Retaining tissue vectors requires tissue_only")
    spacing = float(spacing)
    if not np.isfinite([spacing, rho, contrast, patch_mm]).all() or spacing <= 0 or rho < 0:
        raise ValueError("Expected finite parameters, positive spacing and nonnegative rho")
    width = round(patch_mm / spacing)
    if width < 1 or not math.isclose(width * spacing, patch_mm, rel_tol=1e-6):
        raise ValueError("patch_mm must be a positive whole number of voxels")
    if not 0 <= contrast <= 1 or ensemble < 1:
        raise ValueError("Expected contrast in [0,1] and at least one realization")
    if (len(days) < 2 or days[0] != 0 or any(int(t) != t for t in days)
            or np.any(np.diff(days) <= 0)):
        raise ValueError("Days must be increasing integers starting at zero")
    if (c0.ndim != 3 or c0.shape != diffusion.shape or c0.shape != mask.shape
            or mask.dtype != bool or not mask.any()):
        raise ValueError("Provide matched ZYX volumes and a nonempty boolean tissue mask")
    if (not np.isfinite(c0).all() or c0.min() < 0 or c0.max() > 1 or c0[~mask].any()
            or not np.isfinite(diffusion).all() or diffusion.min() < 0):
        raise ValueError("Invalid diffusivity or density, or density outside tissue")

    tissue = torch.as_tensor(mask, device=device)
    start = torch.as_tensor(c0, dtype=torch.float32, device=device)
    d = torch.as_tensor(diffusion, dtype=torch.float32, device=device) * tissue
    # Six faces, each <= Dmax. Use the worst allowed contrast for both arms
    # so changing the switch strength cannot also change the reference solution.
    dmax = 2 * float(diffusion[mask].max())
    if not isinstance(time_refinement, int) or time_refinement < 1:
        raise ValueError("Time refinement must be a positive integer")
    steps = time_refinement * max(1, math.ceil(6 * dmax / (0.95 * spacing**2)))
    scale = 1 / (steps * spacing**2)
    patches = _Patches(tissue, width)
    make_faces, advance = _faces, _advance
    def restore(a):
        return a
    if tissue_only:
        if __package__:
            from .tissue import Tissue
        else:
            from tissue import Tissue
        patches = Tissue(tissue, patches)
        start, d, tissue = map(patches.take, (start, d, tissue))
        make_faces, advance = patches.faces, patches.advance
        if not retain_tissue_vectors:
            restore = patches.unpack
    shuffled_volumes, records, region_rates, state_counts = [], [], [], []
    cutoff_counts = []
    first_shuffled = None
    first_regional = None
    region_volumes, region_cuts = [], []
    if regional:
        if shuffle_seed is None:
            raise ValueError("Regional matching requires a shuffle seed")
        if __package__:
            from .regional import RegionalMatch
        else:
            from regional import RegionalMatch
        matcher = RegionalMatch(start, d, tissue)

    def trajectory(draw_seed):
        nonlocal first_shuffled, first_regional
        control = None
        c = start
        snapshots = [c]
        if draw_seed is None:
            faces = make_faces(d, scale)
            decay = math.exp(-rho / steps)
        else:
            rng = torch.Generator(device=device).manual_seed(draw_seed)
            migrating = (torch.rand(patches.active.shape, device=device,
                                    generator=rng) < 0.5) & patches.active
            if shuffle_seed is not None:
                if __package__:
                    from .shuffle import ShuffledArm
                else:
                    from shuffle import ShuffledArm
                control = ShuffledArm(patches, shuffle_seed + draw_seed - seed,
                                      tissue, start, CUTOFF)
                shuffled = start
                paired = [shuffled]
                if regional:
                    fourth = start
                    fourth_frames = [fourth]
        for day in range(1, int(days[-1]) + 1):
            if draw_seed is not None:
                migrating = patches.switch(c, migrating, rng)
                bias = (2 * patches.expand(migrating) - 1) * contrast
                faces = make_faces(d * (1 + bias), scale)
                decay = torch.exp((-rho / steps) * (1 - bias))
                if control is not None:
                    matched, moved_bias = control.step(migrating, bias, d, rho, contrast, scale)
                    moved_decay = torch.exp((-rho / steps) * (1 - moved_bias))
                    shuffled = advance(shuffled, make_faces(matched, scale), moved_decay, steps)
                    if day in days:
                        paired.append(shuffled)
                    if regional:
                        moved = migrating.flatten()[control.index].view_as(migrating)
                        changed = patches.expand(migrating ^ moved)
                        region_d, region_rho, cycles = matcher.step(
                            d, rho, bias, moved_bias, matched, changed, scale)
                        fourth = advance(fourth, make_faces(region_d, scale / cycles),
                                          torch.exp(-region_rho / steps), steps, cycles)
                        if day in days:
                            fourth_frames.append(fourth)
            c = advance(c, faces, decay, steps)
            if day in days:
                snapshots.append(c)
        if control is not None:
            trial = torch.stack(paired)
            if not (trial.amin() >= 0 and trial.amax() <= 1):
                raise ArithmeticError("Invalid shuffled trajectory")
            if first_shuffled is None:
                first_shuffled = trial
            shuffled_volumes.append((trial >= CUTOFF).sum((1, 2, 3)))
            records.append(torch.stack(control.rates))
            state_counts.append(torch.stack(control.counts))
            region_rates.append(torch.stack(control.region_rates))
            cutoff_counts.append(torch.stack([
                torch.stack([(a >= t).sum() for t in SENSITIVITY])
                for a in (fk[-1], c, shuffled)]))
            if regional:
                field = torch.stack(fourth_frames)
                if not (field.amin() >= 0 and field.amax() <= 1):
                    raise ArithmeticError("Invalid regional trajectory")
                if first_regional is None:
                    first_regional = field
                region_volumes.append((field >= CUTOFF).sum((1, 2, 3)))
                region_cuts.append(torch.stack([(fourth >= t).sum() for t in SENSITIVITY]))
        return torch.stack(snapshots)

    fk = trajectory(None)
    first = trajectory(seed)
    mean = first.clone()
    m2 = torch.zeros_like(first)
    volumes = []
    for i in range(ensemble):
        if i == 0:
            draw = first
        else:
            draw = trajectory(seed + i)
            delta = draw - mean
            mean.add_(delta / (i + 1))
            m2.addcmul_(delta, draw - mean)
        volumes.append((draw >= CUTOFF).sum((1, 2, 3)))
    fields = dict(fk=fk, hybrid=first, hybrid_mean=mean, hybrid_std=(m2 / ensemble).sqrt())
    output = {key: restore(value).cpu().numpy() for key, value in fields.items()}
    for value in output.values():
        if not (0 <= value.min() and value.max() <= 1.00001):
            raise ArithmeticError("Nonfinite or out-of-bounds density statistics")
    output["days"] = np.asarray(days, dtype=np.int32)
    output["ensemble_volumes_ml"] = torch.stack(volumes).cpu().numpy() * (spacing**3 / 1000)
    if shuffle_seed is not None:
        output.update(randomized=restore(first_shuffled).cpu().numpy(),
                      cutoffs=np.array(SENSITIVITY),
                      last_day_volume_ml=torch.stack(cutoff_counts).cpu().numpy() * (spacing**3 / 1000),
                      randomized_volumes_ml=torch.stack(shuffled_volumes).cpu().numpy() * (spacing**3 / 1000),
                      daily_rates=torch.stack(records).cpu().numpy(),
                      daily_counts=torch.stack(state_counts).cpu().numpy(),
                      baseline_region_rates=torch.stack(region_rates).cpu().numpy())
    if regional:
        output.update(matcher.diagnostics(ensemble, int(days[-1])))
        output.update(regional=restore(first_regional).cpu().numpy(),
                      regional_volumes_ml=torch.stack(region_volumes).cpu().numpy() * (spacing**3 / 1000),
                      regional_last_day_ml=torch.stack(region_cuts).cpu().numpy() * (spacing**3 / 1000))
        if tissue_only:
            output["region_ids"] = patches.unpack(torch.from_numpy(output["region_ids"]).to(device)).cpu().numpy()
    return output


def metrics(fields, mask, spacing):
    """Thresholded volumes, density integrals and within-tissue disagreement."""
    ml = float(spacing)**3 / 1000
    frames = []
    for i, t in enumerate(fields["days"]):
        fk, ca = fields["fk"][i], fields["hybrid"][i]
        a, b = fk >= CUTOFF, ca >= CUTOFF
        count = int(a.sum() + b.sum())
        volumes = fields["ensemble_volumes_ml"][:, i]
        frames.append(dict(
            day=int(t), fk_volume_ml=float(a.sum() * ml), hybrid_volume_ml=float(b.sum() * ml),
            fk_integral_ml=float(fk.sum(dtype=np.float64) * ml),
            hybrid_integral_ml=float(ca.sum(dtype=np.float64) * ml),
            dice=float(2 * (a & b).sum() / count) if count else 1.,
            mae=float(np.abs(fk - ca)[mask].mean(dtype=np.float64)),
            ensemble_volume_mean_ml=float(volumes.mean()),
            ensemble_volume_std_ml=float(volumes.std())))
        if "randomized" in fields:
            shuffled = fields["randomized_volumes_ml"][:, i]
            frames[-1].update(randomized_volume_ml=float(shuffled[0]),
                              randomized_mean_ml=float(shuffled.mean()),
                              randomized_std_ml=float(shuffled.std()),
                              paired_difference_mean_ml=float((volumes-shuffled).mean()))
        if "regional" in fields:
            region = fields["regional_volumes_ml"][:, i]
            frames[-1].update(regional_volume_ml=float(region[0]),
                              regional_mean_ml=float(region.mean()),
                              regional_std_ml=float(region.std()),
                              local_minus_regional_mean_ml=float((volumes-region).mean()))
    return frames


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ensemble", type=int, default=3)
    parser.add_argument("--rho", type=float, default=0.025)
    parser.add_argument("--contrast", type=float, default=0.5)
    parser.add_argument("--patch-mm", type=float, default=4.)
    parser.add_argument("--shuffle-seed", type=int, help="Add one fixed spatial shuffle per draw")
    parser.add_argument("--regional", action="store_true", help="Also match rates within baseline regions")
    parser.add_argument("--time-refinement", type=int, default=1,
                        help="Multiply all arms' PDE steps per day for a time-step check")
    args = parser.parse_args(argv)
    if args.out.suffix != ".npz" or args.input.resolve() == args.out.resolve():
        parser.error("--out must be a separate .npz file")
    with np.load(args.input, allow_pickle=False) as archive:
        case = {k: archive[k] for k in archive.files}
    if case["labels"].shape != case["c0"].shape or case["brain"].shape != case["c0"].shape:
        raise ValueError("Anatomy, labels and initial density must share the same grid")
    options = {k: v for k, v in vars(args).items() if k not in ("input", "out")}
    fields = simulate(case["c0"], case["diffusion"], case["mask"], case["spacing"], **options)
    report = dict(**options, cutoff=CUTOFF, spacing_mm=float(case["spacing"]),
                  frames=metrics(fields, case["mask"], case["spacing"]))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    # Private directories are recommended even for the metric sidecar. Temporary
    # files are mode 0600 and each destination becomes visible only once complete.
    for path in (args.out, args.out.with_suffix(".json")):
        with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            tmp = Path(stream.name)
            try:
                if path.suffix == ".npz":
                    np.savez_compressed(stream, **case, **fields)
                else:
                    stream.write((json.dumps(report, indent=2, allow_nan=False) + "\n").encode())
                stream.close()
                tmp.replace(path)
            finally:
                tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
