"""Fixed-budget, paired 5-fold development experiment. Run in cv/launch.sh."""
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from cv.data import CACHE, ROOT, folds, restore
from cv.geometry import auxiliary
from cv.metrics import evaluate
from cv.model import UNet, infer, region

ARMS = ("base", "global", "aligned", "split")
STEPS, WARM, RAMP, CAL, LEVELS = 512, 64, 48, 32, 5
LR, DECAY = .002, 1e-5


def emit(event, **kwargs):
    print("EVENT " + json.dumps(dict(event=event, ts=time.time_ns()//1000000, **kwargs),
                                allow_nan=False), flush=True)


def rate(step):
    return LR * (.05 + .95 * .5 * (1 + math.cos(math.pi * (step-1) / (STEPS-1))))


class Stream:
    """A step seed specifies both crops and all augmentation choices."""
    def __init__(self, scans, train):
        self.train = train
        self.scans = {i: scans[i] for i in train}
        self.centers = {}
        for i, (x, y) in self.scans.items():
            self.centers[i] = (np.flatnonzero(y.cpu().numpy()),
                               np.flatnonzero(x[-1].cpu().numpy()))

    def batch(self, seed):
        rng = np.random.default_rng(seed)
        xx, yy = [], []
        for j, i in enumerate(rng.choice(self.train, 2, replace=False)):
            x, y = self.scans[i]
            center = np.unravel_index(rng.choice(self.centers[i][j]), y.shape)
            pos = np.clip(np.array(center)-32, 0, np.array(y.shape)-64)
            roi = tuple(slice(a, a+64) for a in pos)
            x, y = x[(slice(None),)+roi], y[roi].unsqueeze(0)
            axes = [i+1 for i in range(3) if rng.random() < .5]
            k = int(rng.integers(4))
            xx.append(x.flip(axes).rot90(k, (-2, -1)))
            yy.append(y.flip(axes).rot90(k, (-2, -1)))
        return (torch.stack(xx).float().contiguous(memory_format=torch.channels_last_3d),
                torch.stack(yy).float())


def new_model(seed):
    torch.manual_seed(seed)
    net = UNet().to("cuda", memory_format=torch.channels_last_3d)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=DECAY, fused=True)
    return net, opt


def calibrate(net, stream, seed):
    net.eval()
    norms = []
    for i in range(CAL):
        x, y = stream.batch(seed*10000 + 5000+i)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            z = net(x).float()
        z.requires_grad_()
        row = []
        for arm in ARMS:
            loss = region(z, y) if arm == "base" else auxiliary(z.sigmoid(), y, arm, levels=LEVELS)
            row.append(torch.autograd.grad(loss, z)[0].norm())
        norms.append(torch.stack(row))
    values = torch.stack(norms).cpu().numpy()
    med = np.median(values, axis=0)
    if not np.all(np.isfinite(values)) or not np.all(med > 0):
        raise ValueError("Invalid training-only logit gradient calibration")
    weights = {a: float(.1*med[0]/v) if j else 0. for j, (a, v) in enumerate(zip(ARMS, med))}
    return weights, dict(zip(ARMS, map(float, med)))


def optimize(net, opt, stream, seed, first, last, arm, weight, report):
    net.train()
    samples = []
    for step in range(first, last+1):
        x, y = stream.batch(seed*10000 + step)
        opt.param_groups[0]["lr"] = rate(step)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z = net(x).float()
        reg = region(z, y)
        aux = (auxiliary(z.sigmoid(), y, arm, levels=LEVELS) if weight else reg.new_zeros(()))
        lam = weight * min(1., max(0., (step-WARM)/RAMP))
        loss = reg + lam * aux
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(net.parameters(), 5.)
        opt.step()
        samples.append(torch.stack([loss.detach(), reg.detach(), aux.detach(), grad.detach(),
                                    (y.amax((2, 3, 4)) == 0).float().mean()]))
        if step % 16 == 0 or step == last:
            avg = torch.stack(samples).mean(0).tolist()
            if not all(map(math.isfinite, avg)):
                raise ValueError("Nonfinite optimization metric")
            report(step, dict(zip(("train_loss", "region_loss", "aux_loss",
                                   "grad_norm", "empty_target_fraction"), avg),
                              lr=rate(step), aux_weight=lam))
            samples.clear()


def checkpoint(path, net, opt, step):
    torch.save(dict(model=net.state_dict(), optimizer=opt.state_dict(), step=step), path)


def score(net, scans, hold, out):
    net.eval()
    rows = []
    for i in hold:
        p = infer(net, scans[i][0])
        pred = (restore(p, (155, 240, 240)) >= .5).cpu().numpy()
        np.savez_compressed(out / f"pred_{i:02d}.npz", mask=pred)
        target = np.load(CACHE / f"{i:02d}_native.npy")
        rows.append(dict(index=i, **evaluate(pred, target)))
    (out/"scores.json").write_text(json.dumps(rows, indent=2, allow_nan=False))
    result = {}
    for k in rows[0]:
        if k != "index":
            vals = [r[k] for r in rows if r[k] is not None]
            result[k] = (sum(vals) if k == "empty" else
                         float(np.mean(vals)) if vals else None)
            if k in ("hd95_mm", "assd_mm"):
                result[k+"_n"] = len(vals)
    return result


def main():
    audit = json.loads((ROOT/"audit.json").read_text())
    if audit["folds"] != json.loads(json.dumps(folds())):
        raise ValueError("Fold definition changed after preprocessing")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    paths = [Path("split_loss.py")] + [Path("cv")/(f+".py") for f in
                                      ("data", "geometry", "metrics", "model", "train")]
    code = hashlib.sha256(b"".join(p.read_bytes() for p in paths)).hexdigest()
    params = dict(patients=20, folds=5, train_n=16, holdout_n=4, fold_seed=2027, steps=STEPS,
                  shared_warmup=WARM, calibration_batches=CAL, calibration_ratio=.1, ramp=RAMP,
                  base_lr=LR, weight_decay=DECAY, schedule="cosine to 5%", optimizer="AdamW",
                  clip_norm=5, precision="BF16 autocast / FP32 loss / FP64 box sums",
                  network="3D UNet 16-32-64-128 GroupNorm SiLU", batch_size=2, patch_side=64,
                  sampling="one foreground + one FLAIR nonzero", augment="flips and axial quarter turns",
                  spacing_mm=2, scoring_mm=1, threshold=.5, target="whole tumor", levels=LEVELS,
                  region="0.5 Dice + 0.5 BCE", checkpoint="final", gpu=torch.cuda.get_device_name(),
                  torch_version=str(torch.__version__), cuda=torch.version.cuda,
                  container="nvcr.io/nvidia/pytorch:25.11-py3", code_sha256=code,
                  split_sha256=audit["split_sha256"], manifest_sha256=audit["manifest_sha256"])
    with (ROOT/"config.json").open("x") as f:
        json.dump(params, f, indent=2)
    emit("config", params=params)
    scans = {i: tuple(torch.from_numpy(np.load(CACHE/f"{i:02d}_{name}.npy")).cuda()
                      for name in ("image", "target")) for i in range(20)}
    for fold, (train, hold) in enumerate(folds(), 1):
        seed = 16 + fold
        stream = Stream(scans, train)
        net, opt = new_model(seed)
        warm = []
        t0 = time.monotonic()
        optimize(net, opt, stream, seed, 1, WARM, "base", 0., lambda s, m: warm.append((s, m)))
        warm_seconds = time.monotonic() - t0
        shared = ROOT/f"warm_{fold}.pt"
        checkpoint(shared, net, opt, WARM)
        weights, med = calibrate(net, stream, seed)
        for arm in ARMS:
            out = ROOT / f"f{fold}_{arm}"
            out.mkdir()
            pair = dict(fold=fold, arm=arm)
            emit("start", **pair, params=dict(**pair, seed=seed, weight=weights[arm],
                                             median_region_grad=med["base"], median_arm_grad=med[arm]))
            def log(step, metrics):
                emit("step", **pair, step=step, metrics=metrics)
            for s, m in warm:
                log(s, m)
            net, opt = new_model(seed)
            state = torch.load(shared, map_location="cuda", weights_only=True)
            net.load_state_dict(state["model"])
            opt.load_state_dict(state["optimizer"])
            del state
            torch.cuda.reset_peak_memory_stats()
            t0 = time.monotonic()
            optimize(net, opt, stream, seed, WARM+1, STEPS, arm, weights[arm], log)
            train_seconds = time.monotonic() - t0
            peak = torch.cuda.max_memory_allocated() / 2**20
            checkpoint(out/"final.pt", net, opt, STEPS)
            t0 = time.monotonic()
            scores = score(net, scans, hold, out)
            emit("end", **pair, step=STEPS, metrics=dict(**scores, train_seconds=train_seconds,
                 shared_warmup_seconds=warm_seconds, peak_MiB=peak, eval_seconds=time.monotonic()-t0))
    emit("complete")


if __name__ == "__main__":
    main()

