"""Full-resolution region baseline and portable step-boundary checkpoints."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import tempfile
import time

import numpy as np
import torch

from miccai import data, model


LR, DECAY = 3e-4, 1e-5
SCHEDULE = 20_000
SEED = 17
STAGES = ("overfit", "continuous", "interrupted", "resumed")


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


def optimizer(net, steps):
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=DECAY,
                            fused=next(net.parameters()).is_cuda)
    return opt, torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)


def dice(prob, label):
    pred = (prob >= .5).flatten(1)
    true = label.bool().flatten(1)
    denom = pred.sum(1) + true.sum(1)
    return torch.where(denom > 0, (2 * (pred & true).sum(1)).float() / denom, 1.)


def update(net, opt, sched, x, y):
    net.train()
    opt.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):
        logits = net(x).float()
    loss = model.region(logits, y)
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite training loss")
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 5., error_if_nonfinite=True)
    lr = opt.param_groups[0]["lr"]
    opt.step()
    sched.step()
    return dict(region_loss=loss.item(), learning_rate=lr, gradient_norm=norm.item(),
                batch_dice=dice(logits.detach().sigmoid(), y).mean().item())


def snapshot(net, opt, sched, step, meta):
    # Standard tensors and primitives only, so loading never needs unrestricted pickle.
    name, keys, pos, gauss, cached = np.random.get_state()
    return dict(version=1, config=meta, step=step, model=net.state_dict(),
                optimizer=opt.state_dict(), scheduler=sched.state_dict(),
                python=random.getstate(), numpy=(name, keys.tolist(), pos, gauss, cached),
                cpu=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if next(net.parameters()).is_cuda else [])


def save(path, *args):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        try:
            torch.save(snapshot(*args), tmp)
            tmp.flush()
            os.fsync(tmp.fileno())
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


def read(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def restore(path, net, opt, sched, meta):
    state = read(path)
    if (state["version"] != 1 or state["config"] != meta
            or state["step"] != state["scheduler"]["last_epoch"]):
        raise ValueError("Incompatible checkpoint metadata or step")
    if len(state["cuda"]) != (torch.cuda.device_count() if next(net.parameters()).is_cuda else 0):
        raise ValueError("CUDA device count differs")
    net.load_state_dict(state["model"])
    opt.load_state_dict(state["optimizer"])
    sched.load_state_dict(state["scheduler"])
    random.setstate(state["python"])
    name, keys, *rest = state["numpy"]
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), *rest))
    torch.set_rng_state(state["cpu"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])
    return state["step"]


def same(a, b):
    """Compare every nested training state field, including tensor type and values."""
    if type(a) is not type(b):
        raise ValueError("State type changed")
    if isinstance(a, torch.Tensor):
        if a.dtype != b.dtype or not torch.equal(a, b):
            raise ValueError("Tensor drift")
    elif isinstance(a, dict):
        if a.keys() != b.keys():
            raise ValueError("Missing state key")
        for key in a:
            same(a[key], b[key])
    elif isinstance(a, (tuple, list)):
        if len(a) != len(b):
            raise ValueError("State length changed")
        for x, y in zip(a, b):
            same(x, y)
    elif a != b:
        raise ValueError("State value drift")


def code_hash():
    return hashlib.sha256(b"".join((Path(__file__).parent / name).read_bytes()
                                  for name in ("data.py", "model.py", "train.py"))).hexdigest()


def config(cohort, seed, fixed):
    return dict(seed=seed, patch=96, batch_size=2, lr=LR, weight_decay=DECAY,
                schedule_steps=SCHEDULE, augment=not fixed, split=cohort.split,
                manifest=cohort.manifest_sha256, code=code_hash(), image=os.environ["IMAGE_ID"])


def timestamp():
    return time.time_ns() // 1_000_000


def record(path, value):
    with path.open("x") as f:
        json.dump(value, f, allow_nan=False, sort_keys=True)


def fixed_batch(cohort, seed):
    # Require two measurable positive targets only for the memorization check.
    for i in range(32):
        batch = data.batch(cohort, seed, i, augment=False)
        if batch[1].flatten(1).sum(1).min() >= 1:
            return batch
    raise ValueError("Could not obtain two nonempty development targets")


def on_device(batch):
    x, y, trace = batch
    return x.to("cuda", memory_format=torch.channels_last_3d), y.cuda(), trace


@torch.no_grad()
def measure(net, x, y):
    net.eval()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return dice(net(x).float().sigmoid(), y)


def optimize(folder, stage, cohort, until, resume=None, seed=SEED):
    """Run a bounded job. Read data by update index, independently of global RNG."""
    fixed = stage == "overfit"
    if fixed and cohort.split != "development":
        raise ValueError("Overfit is a development check")
    seed_all(seed)
    meta = config(cohort, seed, fixed)
    net = model.UNet().to("cuda", memory_format=torch.channels_last_3d)
    opt, sched = optimizer(net, SCHEDULE)
    first = restore(resume, net, opt, sched, meta) if resume else 0
    if not first < until <= SCHEDULE:
        raise ValueError("Invalid training interval")
    fixed_pair = on_device(fixed_batch(cohort, seed)) if fixed else None
    traces, history = [], []
    checkpoint = folder / "state.pt"
    with (folder / "progress.jsonl").open("x") as log:
        for i in range(first, until):
            x, y, trace = fixed_pair or on_device(data.batch(cohort, seed, i))
            metrics = update(net, opt, sched, x, y)
            step = i + 1
            if not fixed or i == first:
                traces.append(trace)
            stop = False
            if fixed and (step % 10 == 0 or step == until or step == 1):
                scores = measure(net, x, y)
                metrics.update(patch_dice=scores.mean().item(),
                               min_patch_dice=scores.min().item())
                stop = metrics["min_patch_dice"] >= .95
            item = dict(ts=timestamp(), step=step, metrics=metrics)
            history.append(item)
            log.write(json.dumps(item, allow_nan=False) + "\n")
            log.flush()
            if step % 10 == 0 or stop or step == until or step == first + 1:
                print(stage, step, json.dumps(metrics), flush=True)
            if step % 100 == 0 or step == until or stop:
                save(checkpoint, net, opt, sched, step, meta)
            if stop:
                break
    record(folder / "trace.json", traces)
    return dict(params=dict(start_step=first, updates=step-first, augment=not fixed),
                metrics=dict(final_loss=metrics["region_loss"], completed_step=step,
                             **({k: metrics[k] for k in ("patch_dice", "min_patch_dice")}
                                if fixed else {})), history=history)


def run(stage, folder, function):
    """Record aggregate run metadata separately from any private state or arrays."""
    folder.mkdir(mode=0o700)
    started = timestamp()
    torch.cuda.reset_peak_memory_stats()
    report = dict(name=stage, start_ms=started, status="FAILED",
                  metrics={}, history=[], params={})
    try:
        report.update(function())
        torch.cuda.synchronize()
        if stage == "overfit" and report["metrics"]["min_patch_dice"] < .95:
            raise RuntimeError("Two-patch Dice threshold not met")
        report["status"] = "FINISHED"
    finally:
        report["end_ms"] = timestamp()
        report["metrics"].update(elapsed_s=(report["end_ms"] - started)/1000,
                                 peak_gib=torch.cuda.max_memory_allocated() / 2**30)
        report["params"]["stage"] = stage
        record(folder / "result.json", report)
        print(stage, report["status"], json.dumps(report["metrics"]), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=(*STAGES, "train"))
    cli.add_argument("--until", type=int, required=True)
    cli.add_argument("--resume", type=Path)
    cli.add_argument("--seed", type=int, default=SEED)
    args = cli.parse_args()
    os.umask(0o077)
    root = Path("/out")
    output = root / args.stage
    if args.stage == "resumed":
        args.resume = root / "interrupted/state.pt"
    if args.resume and args.stage not in ("resumed", "train"):
        cli.error("A fresh development comparison cannot start from a checkpoint")
    split = "train" if args.stage == "train" else "development"
    run(args.stage, output, lambda: optimize(output, args.stage, data.Cohort("/input", split),
                                            args.until, args.resume, args.seed))
