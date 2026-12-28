"""Paired inverse fits. This stage never opens the validation set."""
import copy
import hashlib
import json
from pathlib import Path
import time
import sys
import torch

from fisher import normalized, render
from inverse import (ARMS, BATCH, STEPS, WARM, Inverse, batches, calibrate, compare_geometry,
                     features, state_hash)
from aggregate import SEEDS


@torch.no_grad()
def observations(sim, plain=False):
    mu, metric = sim["mu"], sim["metric"]
    inputs, targets = [], []
    for i in range(0, len(mu), 16):
        s = slice(i, i+16)
        obs = render(mu[s, 2:], metric[s], sim.get("input_r", sim["r"])[s, :2], soft=False)
        inputs.append(features(obs, plain))
        targets.append(render(mu[s, 2:], metric[s], sim["r"][s, :2], n=32))
    return dict(inputs=tuple(torch.cat(v) for v in zip(*inputs)), metric=metric,
                target=torch.cat(targets), labels=normalized(mu))


def train_seed(folder, data, table, seed, plain):
    torch.manual_seed(seed)
    cpu = batches(len(data["labels"]), seed)
    order = cpu.cuda()
    model = Inverse(plain).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=1e-4)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=.00005)
    records = []

    def advance(start, end, arm, weight):
        losses = []
        for k in range(start, end):
            idx = order[k]
            opt.zero_grad(set_to_none=True)
            z = model(*(v[idx] for v in data["inputs"]))
            mse = (z-data["labels"][idx]).square().mean()
            loss = mse
            if weight:
                geo = compare_geometry(z, data["metric"][idx], table, data["target"][idx], arm)
                loss = loss + weight*min(1., (k+1-WARM)/50)*geo
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            lr.step()
            losses.append(mse.detach())
        return float(torch.stack(losses[-50:]).mean())

    print("Warm-up", seed, flush=True)
    advance(0, WARM, "mse", 0.)
    weights = calibrate(model, data, order, table)
    warm = copy.deepcopy((model.state_dict(), opt.state_dict(), lr.state_dict()))
    digest = state_hash(model)
    print("Gradient weights", seed, weights, flush=True)
    for arm in ARMS:
        net_state, opt_state, lr_state = copy.deepcopy(warm)
        model.load_state_dict(net_state)
        opt.load_state_dict(opt_state)
        lr.load_state_dict(lr_state)
        assert state_hash(model) == digest and lr.last_epoch == WARM
        model.train()
        t = time.perf_counter()
        weight = weights.get(arm, 0.)
        tail = advance(WARM, STEPS, arm, weight)
        elapsed = time.perf_counter()-t
        torch.save(model.state_dict(), folder / f"{seed}-{arm}.pt")
        record = dict(seed=seed, arm=arm, weight=weight, warm_hash=digest,
                      batches_hash=hashlib.sha256(cpu.numpy().tobytes()).hexdigest(),
                      final_hash=state_hash(model), last50_mse=tail, postwarm_seconds=elapsed)
        records.append(record)
        print("Trained", seed, arm, "MSE", tail, "seconds", round(elapsed, 2), flush=True)
    return records


def run(root, mode):
    import physicsnemo
    plain = mode == "plain"
    source = root if mode == "fixed" else root / "variable"
    folder = root if mode == "fixed" else root / mode
    folder.mkdir(exist_ok=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    sim = torch.load(source / "train.pt", map_location="cuda", weights_only=True)
    data = observations(sim, plain)
    report = dict(physicsnemo=physicsnemo.__version__, torch=str(torch.__version__),
                  cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(), batch=BATCH,
                  steps=STEPS, warmup=WARM, mode=mode,
                  parameters=sum(p.numel() for p in Inverse(plain).parameters()),
                  training=len(data["labels"]), runs=[])
    print(report, flush=True)
    for seed in SEEDS:
        report["runs"].extend(train_seed(folder, data, sim["table"], seed, plain))
        (folder / "training.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    mode, = sys.argv[1:]
    if mode not in ("fixed", "variable", "plain"):
        raise ValueError("Invalid protocol")
    run(Path("/out"), mode)
