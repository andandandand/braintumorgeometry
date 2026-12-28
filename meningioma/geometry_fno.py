"""Paired PhysicsNeMo training with the project's three shape losses and a width control."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

from spark_fno import fit

# The Spark launcher stages just these two modules alongside the synthetic code.
if (Path(__file__).resolve().parents[1] / "split-loss").is_dir():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "split-loss"))
from cv.geometry import auxiliary
from split_loss import surface_area

ARMS = ("mse", "global", "aligned", "split", "band")
SEEDS = (2027, 2028, 2029)
WARM, RAMP, CAL = 64, 48, 32


def geometry_term(p, target, arm):
    if arm == "band":
        # A soft transition volume divided by gradient area, in mm at 1 mm spacing.
        def log_width(c):
            area = surface_area(c).sum((-3, -2, -1))
            band = (4 * c * (1 - c)).sum((-3, -2, -1))
            return (band + 1e-6).log() - (area + 1e-6).log()
        return (log_width(p) - log_width(target)).square().mean()

    def mirror(c):
        return torch.cat((c.flip(2), c), dim=2)
    return auxiliary(mirror(p), mirror(target), arm, spacing=1.0, levels=4)


def ramp(update):
    return min(1.0, max(0.0, (update - WARM) / RAMP))


def calibrate(batches):
    """Scale each term to 10% of the median MSE gradient at the FNO output."""
    norms = []
    for prediction, y, horizon in batches:
        p = prediction.detach().requires_grad_()
        chain = (p * (1 - p) * horizon).detach()
        row = []
        for arm in ARMS:
            obj = (p-y).square().mean() if arm == "mse" else geometry_term(p, y, arm)
            grad, = torch.autograd.grad(obj, p)
            row.append((grad * chain).norm())
        norms.append(torch.stack(row))
    med = np.median(torch.stack(norms).cpu().numpy(), axis=0)
    if not (np.isfinite(med).all() and (med > 0).all()):
        raise ValueError(f"invalid training gradient norms {med}")
    return {arm: float(0.1 * med[0] / m) for arm, m in zip(ARMS[1:], med[1:])}


class Penalty:
    def __init__(self, arm, seed, shared):
        self.arm, self.seed, self.shared = arm, seed, shared

    def prepare(self, completed, predict, x, y, net):
        if completed != WARM:
            return
        h = hashlib.sha256()
        for p in net.parameters():
            h.update(p.detach().cpu().numpy().tobytes())
        self.warm_hash = h.hexdigest()
        if not self.shared:
            # A separate CPU generator keeps subsequent CUDA training indices intact.
            rng = torch.Generator().manual_seed(self.seed + 5000)
            idx = torch.randperm(len(x), generator=rng)[:CAL * 4].reshape(CAL, 4)

            def calibration_batches():
                for indices in idx:
                    u = x[indices]
                    with torch.no_grad():
                        pred = predict(u)
                    yield pred, y[indices], u[:, 4:5]

            self.shared.update(warm=self.warm_hash, weights=calibrate(calibration_batches()))
        if self.shared["warm"] != self.warm_hash:
            raise RuntimeError("unmatched warmup parameters")
        self.weight = self.shared["weights"].get(self.arm, 0.0)

    def loss(self, update, mse, pred, target):
        if self.arm == "mse" or update <= WARM:
            return mse
        return mse + ramp(update) * self.weight * geometry_term(pred, target, self.arm)

    def record(self, batches):
        digest = hashlib.sha256(batches.cpu().numpy().tobytes()).hexdigest()
        if self.shared.setdefault("batches", digest) != digest:
            raise RuntimeError("unmatched training samples")
        return dict(arm=self.arm, weight=self.weight, warm_sha256=self.warm_hash,
                    batches_sha256=digest)


def compare(base, out, seed):
    shared = {}
    for arm in ARMS:
        folder = out / f"{seed}-{arm}"
        folder.mkdir()
        print("TRAIN", seed, arm, flush=True)
        fit(folder, seed=seed, pairs=base / "pairs.npz", penalty=Penalty(arm, seed, shared))
        if seed == 2027 and arm == "mse":
            with np.load(base / "predictions.npz") as old, np.load(folder / "predictions.npz") as new:
                np.testing.assert_array_equal(old["predicted"], new["predicted"])
            print("Reproduced original predictions exactly", flush=True)
        r = json.loads((folder / "spark.json").read_text())
        print("COMPLETE", seed, arm, r["weight"], r["training_seconds"], flush=True)


if __name__ == "__main__":
    compare(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
