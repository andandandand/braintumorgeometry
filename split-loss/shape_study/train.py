"""Fresh split, curvature and roughness fits on the native development folds."""
import numpy as np
import torch

from boundary import train as pilot
from cv.geometry import auxiliary
from shape_study.losses import curvature_loss, roughness_loss

ARMS = ("split", "curvature", "roughness")


def geometry(p, y, arm, levels=pilot.LEVELS):
    if arm == "split":
        return auxiliary(p,y,"split",spacing=1.,levels=levels)
    if arm == "curvature":
        return curvature_loss(p,y)
    if arm == "roughness":
        return roughness_loss(p,y)
    raise ValueError(f"Unknown shape objective {arm!r}")


def objective(z, y, d, arm, weight, levels=pilot.LEVELS):
    p = z.sigmoid()
    dice, boundary = pilot.base_terms(p,y,d)
    geom = geometry(p,y,arm,levels)
    return dice + boundary + weight*geom, geom


def calibrated_weights(rows):
    """Match the original ratio of median logit-gradient norms, including even N."""
    values = rows.detach().cpu().numpy()
    med = np.median(values,axis=0)
    if not np.isfinite(values).all() or not (med > 0).all():
        raise ValueError("Invalid training-only gradient calibration")
    weights = {a:float(.1*med[0]/v) for a,v in zip(ARMS, med[1:])}
    return weights, dict(zip(("base",*ARMS), map(float,med)))


def calibrate(net, stream, seed):
    net.eval()
    norms = []
    for i in range(pilot.CAL):
        x,y,d = stream.batch(seed*10000 + 5000+i)
        with torch.no_grad(),torch.autocast("cuda",dtype=torch.bfloat16):
            z = net(x).float()
        z.requires_grad_()
        losses = [pilot.objective(z,y,d,"base",0)[0]]
        losses.extend(geometry(z.sigmoid(),y,arm) for arm in ARMS)
        norms.append(torch.stack([torch.autograd.grad(loss,z)[0].norm() for loss in losses]))
    return calibrated_weights(torch.stack(norms))


if __name__ == "__main__":
    pilot.main(arms=ARMS,calibrator=calibrate,loss_fn=objective,
               extra_sources=("shape_study/train.py","shape_study/losses.py"))
