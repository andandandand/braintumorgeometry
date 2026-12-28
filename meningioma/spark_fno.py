"""Fit an NVIDIA PhysicsNeMo FNO on the Spark using synthetic solver snapshots."""
import json
from pathlib import Path
import sys
import time

import numpy as np


def score(pred, target, *, include_counts=False):
    """Score one full 3D field. The synthetic reference mask is always nonempty."""
    p, y = pred.astype(np.float64), target.astype(np.float64)
    m, n = p >= 0.5, y >= 0.5
    predicted, reference = np.count_nonzero(m), np.count_nonzero(n)
    overlap = np.count_nonzero(m & n)
    counts = dict(pred_voxels=predicted, ref_voxels=reference, overlap_voxels=overlap)
    return {
        "relative_l2": float(np.sqrt(np.sum((p-y)**2) / np.sum(y**2))),
        "volume_error_pct": float(100 * abs(p.sum() / y.sum() - 1)),
        "dice": 2 * overlap / (predicted + reference),
        **(counts if include_counts else {}),
    }


def fit(folder, *, seed=2027, pairs=None, penalty=None):
    import torch
    import physicsnemo
    from physicsnemo.models.fno import FNO

    steps, batch_size = 600, 4
    torch.manual_seed(seed)
    config = dict(in_channels=5, out_channels=1, dimension=3, latent_channels=12,
                  num_fno_layers=3, num_fno_modes=[5, 6, 6], padding=0,
                  coord_features=False)
    net = FNO(**config).cuda()
    with np.load(pairs if pairs is not None else folder / "pairs.npz") as data:
        split = int(data["split"])
        x, y = torch.from_numpy(data["x"]).cuda(), torch.from_numpy(data["y"]).cuda()
        designs = data["designs"]
    if split != 144 or len(x) != 168 or len(y) != len(x):
        raise ValueError("unexpected design, regenerate pairs with cases.py")
    opt = torch.optim.AdamW(net.parameters(), lr=0.003, weight_decay=1e-5)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.0001)
    report = dict(physicsnemo=physicsnemo.__version__, torch=str(torch.__version__),
                  cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0),
                  train_fields=split, test_fields=len(x)-split, seed=seed, steps=steps,
                  batch_size=batch_size, config=config, parameters=sum(p.numel() for p in net.parameters()))
    print(json.dumps(report), flush=True)

    def predict(inputs):
        # A bounded correction to the initial fraction, zero at t=0.
        start = torch.logit(inputs[:, :1], eps=1e-6)
        return torch.sigmoid(start + inputs[:, 4:5] * net(inputs))

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.perf_counter()
    losses = []
    batches = []
    for step in range(steps):
        indices = torch.randint(split, (batch_size,), device="cuda")
        if penalty is not None:
            batches.append(indices)
            penalty.prepare(step, predict, x[:split], y[:split], net)
        opt.zero_grad(set_to_none=True)
        pred = predict(x[indices])
        mse = (pred - y[indices]).square().mean()
        loss = mse if penalty is None else penalty.loss(step + 1, mse, pred, y[indices])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        losses.append(mse.detach())
        if (step + 1) % 100 == 0:
            print(step + 1, "mean MSE over 100 updates", torch.stack(losses[-100:]).mean().item(),
                  "elapsed", round(time.perf_counter()-start, 2), flush=True)
    torch.cuda.synchronize()
    report["training_seconds"] = time.perf_counter() - start
    report["peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
    report["mse_first_100"] = torch.stack(losses[:100]).mean().item()
    report["mse_last_100"] = torch.stack(losses[-100:]).mean().item()
    if penalty is not None:
        report.update(penalty.record(torch.stack(batches)))
    torch.save(net.state_dict(), folder / "weights.pt")
    net.eval()
    with torch.inference_mode():
        predicted = torch.cat([predict(b) for b in x[split:].split(batch_size)])
        net.load_state_dict(torch.load(folder / "weights.pt", weights_only=True))
        replay = torch.cat([predict(b) for b in x[split:].split(batch_size)])
        torch.testing.assert_close(predicted, replay)
        report["reload_max_difference"] = float((predicted - replay).abs().max())
    prediction = predicted[:, 0].cpu().numpy()
    initial = x[split:, 0].cpu().numpy()
    reference = y[split:, 0].cpu().numpy()
    if not np.isfinite(prediction).all():
        raise ArithmeticError("nonfinite predictions")
    np.savez_compressed(folder / "predictions.npz", initial=initial, predicted=prediction,
                        reference=reference, designs=designs[split//6:])
    rows = []
    for i, (p, c, target) in enumerate(zip(prediction, initial, reference)):
        rows.append(dict(case=i//6, diffusivity=0.35 if i%6 >= 3 else 0.0, year=1+i%3,
                         fno=score(p, target), persistence=score(c, target)))
    for method in ("fno", "persistence"):
        report[method] = {k:float(np.mean([r[method][k] for r in rows])) for k in rows[0][method]}
    print(json.dumps(report, indent=2))
    report["per_field"] = rows
    (folder / "spark.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    fit(Path(sys.argv[1]))
