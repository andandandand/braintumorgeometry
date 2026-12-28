"""Replay held-out predictions on two grids, retaining one row per field."""
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
import sys

import numpy as np

from cases import designs, DIFFUSIVITIES, N_TRAIN, samples
from ray_width import ray_stats
from spark_fno import score
from spark_replay import width


def measure(pred, ref, h):
    p, r = width(pred, h), width(ref, h)
    bias = None if p is None or r is None else float(p - r)
    return dict(pred_mm=p, ref_mm=r, width_bias_mm=bias,
                width_abs_mm=None if bias is None else abs(bias),
                **ray_stats(pred, ref, h), **score(pred, ref, include_counts=True))


def _fine(task):
    return samples(*task, h=0.5)


def finer_cases(base, out):
    tasks = [(row, d) for row in designs()[N_TRAIN:] for d in DIFFUSIVITIES]
    with ProcessPoolExecutor(max_workers=4) as pool:
        pairs = list(pool.map(_fine, tasks))
    x, y = (np.concatenate(s) for s in zip(*pairs))
    with np.load(base / "fine.npz") as old:
        for i in range(2):
            np.testing.assert_array_equal(y[i*3:i*3+3, 0], old[f"reference_{i}"])
    np.savez(out / "fine_cases.npz", x=x, y=y)


def evaluate(base, out):
    import torch
    import physicsnemo
    from physicsnemo.models.fno import FNO
    from geometry_fno import ARMS, SEEDS

    with np.load(base / "pairs.npz") as saved:
        split = int(saved["split"])
        np.testing.assert_array_equal(saved["designs"], designs())
        x, y = saved["x"][split:], saved["y"][split:, 0]
    with np.load(out / "fine_cases.npz") as saved:
        xf, yf = saved["x"], saved["y"][:, 0]
    with np.load(base / "fine.npz") as old:
        fine_original = np.concatenate([old[f"prediction_{i}"] for i in range(2)])
        np.testing.assert_array_equal(yf[:6], np.concatenate([old[f"reference_{i}"] for i in range(2)]))
    assert len(x) == len(xf) == 24
    np.testing.assert_array_equal(x[:, 1:, 0, 0, 0], xf[:, 1:, 0, 0, 0])
    rows, runs, profiles = [], [], {}
    for seed in SEEDS:
        for arm in ARMS:
            path = out / f"{seed}-{arm}"
            info = json.loads((path / "spark.json").read_text())
            assert info["seed"] == seed and info["arm"] == arm
            assert info["physicsnemo"] == physicsnemo.__version__
            net = FNO(**info["config"]).cuda().eval()
            net.load_state_dict(torch.load(path / "weights.pt", map_location="cuda", weights_only=True))

            @torch.inference_mode()
            def infer(inputs, batch):
                result = []
                for u in torch.from_numpy(inputs).cuda().split(batch):
                    logits = torch.logit(u[:, :1], eps=1e-6) + u[:, 4:5] * net(u)
                    result.append(torch.sigmoid(logits)[:, 0].cpu().numpy())
                return np.concatenate(result)

            coarse, fine = infer(x, 4), infer(xf, 3)
            with np.load(path / "predictions.npz") as saved:
                np.testing.assert_array_equal(coarse, saved["predicted"])
                np.testing.assert_array_equal(y, saved["reference"])
            if seed == 2027 and arm == "mse":
                np.testing.assert_array_equal(fine_original, fine[:6])
            if not np.isfinite(fine).all():
                raise ValueError(f"nonfinite output for {seed}-{arm}")
            np.save(path / "fine_pred.npy", fine)
            profiles[f"{seed}_{arm}"] = fine[[2, 5], :, 48, 48]
            for h, predictions, truth in [(1.0, coarse, y), (0.5, fine, yf)]:
                for i, (p, r) in enumerate(zip(predictions, truth)):
                    rows.append(dict(seed=seed, arm=arm, h_mm=h, case=i//6,
                                     diffusivity=DIFFUSIVITIES[(i//3) % 2],
                                     year=1+i%3, **measure(p, r, h)))
            print(seed, arm, "exact replay, 48 fields scored", flush=True)
            runs.append({k:info[k] for k in ("seed", "arm", "weight", "batches_sha256",
                         "warm_sha256", "training_seconds", "peak_allocated_mib",
                         "mse_first_100", "mse_last_100", "reload_max_difference")})
    for seed in SEEDS:
        for key in ("warm_sha256", "batches_sha256"):
            assert len({r[key] for r in runs if r["seed"] == seed}) == 1
    for name, records in [("fields", rows), ("runs", runs)]:
        with (out / f"{name}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=records[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
    profiles = {"solver": yf[[2, 5], :, 48, 48], **profiles}
    with (out / "profiles.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["diffusivity", "depth_mm", *profiles])
        for i, d in enumerate(DIFFUSIVITIES):
            for z in range(yf.shape[1]):
                writer.writerow([d, (z + 0.5) * 0.5, *(p[i, z] for p in profiles.values())])


if __name__ == "__main__":
    stage, base, out = sys.argv[1:]
    {"fine": finer_cases, "eval": evaluate}[stage](Path(base), Path(out))
