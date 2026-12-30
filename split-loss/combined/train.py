"""Match the initial gradient strength of split and split-plus-curvature losses."""
import argparse
from functools import partial
import math

import numpy as np
import torch

from boundary import train as pilot
from shape_study.train import geometry, objective as shape_objective

ARMS = ("split", "combined")


def objective(z, y, d, arm, weight, *, ratio, levels=pilot.LEVELS):
    """Add the two shape gradients to a single Dice + boundary objective."""
    if arm == "split":
        return shape_objective(z, y, d, arm, weight, levels=levels)
    if arm != "combined" or not 0 < ratio < math.inf:
        raise ValueError("Expected the combined arm and a finite positive ratio")
    p = z.sigmoid()
    dice, boundary = pilot.base_terms(p, y, d)
    geom = geometry(p, y, "split", levels) + ratio * geometry(p, y, "curvature")
    return dice + boundary + weight * geom, geom


def _ratio(s, c, fraction):
    if not 0 < fraction < math.inf:
        raise ValueError("Expected a finite positive curvature fraction")
    return fraction * float(s) / float(c)


def calibrated_weights(base_norms, splits, curvatures, *, fraction=1.):
    """Each row is one matched calibration batch, never a held-out patient."""
    if splits.shape != curvatures.shape or base_norms.shape != (len(splits),):
        raise ValueError("Unpaired calibration gradients")

    def median(values):
        raw = values.detach().cpu().numpy()
        med = np.median(raw)
        if not np.isfinite(raw).all() or not med > 0:
            raise ValueError("Invalid training gradient calibration")
        return med

    # Keep the original per-batch reduction and the midpoint median for even N.
    b = median(base_norms)
    s = median(torch.stack([g.norm() for g in splits]))
    c = median(torch.stack([g.norm() for g in curvatures]))
    ratio = _ratio(s, c, fraction)
    joint = median(torch.stack([(gs + ratio * gc).norm()
                                for gs, gc in zip(splits, curvatures)]))
    weights = dict(split=float(.1 * b / s), combined=float(.1 * b / joint))
    medians = dict(base=float(b), split=float(s), curvature=float(c), combined=float(joint))
    return weights, medians


def calibrate(net, stream, seed, *, fraction=1.):
    net.eval()
    base, splits, curvatures = [], [], []
    for i in range(pilot.CAL):
        x, y, d = stream.batch(seed * 10000 + 5000 + i)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            z = net(x).float()
        z.requires_grad_()
        common = pilot.objective(z, y, d, "base", 0)[0]
        base.append(torch.autograd.grad(common, z)[0].norm())
        for name, gradients in (("split", splits), ("curvature", curvatures)):
            loss = geometry(z.sigmoid(), y, name)
            gradients.append(torch.autograd.grad(loss, z)[0])
    return calibrated_weights(torch.stack(base), torch.stack(splits), torch.stack(curvatures),
                              fraction=fraction)


def fold_loss(medians, *, fraction=1.):
    return partial(objective, ratio=_ratio(medians["split"], medians["curvature"], fraction))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weak", action="store_true",
                        help="Set the initial curvature gradient to 1/4 of the split gradient")
    fraction = .25 if parser.parse_args().weak else 1.
    pilot.main(arms=ARMS, calibrator=partial(calibrate, fraction=fraction),
               loss_factory=partial(fold_loss, fraction=fraction),
               extra_config={"curvature_fraction": fraction},
               extra_sources=("shape_study/train.py", "shape_study/losses.py", "combined/train.py"))
