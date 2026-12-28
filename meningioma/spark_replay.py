"""Replay a saved FNO in a fresh process, including a finer-grid check."""
import json
from pathlib import Path
import sys

import numpy as np

from cases import designs, samples, DIFFUSIVITIES, N_TRAIN
from spark_fno import score


def width(c, h):
    line = c[:, c.shape[1]//2, c.shape[2]//2].astype(float)
    depths = []
    for level in (0.9, 0.1):
        crossings = np.flatnonzero(np.diff(line >= level))
        if len(crossings) != 1 or line[0] < level:
            return None
        i = int(crossings[0])
        depths.append(h * (i + 0.5 + (level-line[i]) / (line[i+1]-line[i])))
    return depths[1] - depths[0]


def replay(folder):
    import torch
    import physicsnemo
    from physicsnemo.models.fno import FNO

    report = json.loads((folder / "spark.json").read_text())
    assert physicsnemo.__version__ == report["physicsnemo"]
    net = FNO(**report["config"]).cuda().eval()
    net.load_state_dict(torch.load(folder / "weights.pt", map_location="cuda", weights_only=True))

    @torch.inference_mode()
    def predict(x):
        x = torch.from_numpy(x).cuda()
        logits = torch.logit(x[:, :1], eps=1e-6) + x[:, 4:5] * net(x)
        return torch.sigmoid(logits)[:, 0].cpu().numpy()

    with np.load(folder / "pairs.npz") as data:
        held = data["x"][int(data["split"]):]
    with np.load(folder / "predictions.npz") as saved:
        previous = saved["predicted"]
        refs = saved["reference"]
    predicted = np.concatenate([predict(batch) for batch in np.split(held, 6)])
    np.testing.assert_allclose(previous, predicted, rtol=1e-5, atol=1e-6)
    results = {"fresh_process_max_difference": float(abs(previous-predicted).max()), "year_3": []}
    print("Checkpoint replay", results["fresh_process_max_difference"])
    fine = {}
    for index, d in enumerate(DIFFUSIVITIES):
        x, y = samples(designs()[N_TRAIN], d, h=0.5)
        pred = predict(x)
        fine[f"prediction_{index}"] = pred
        fine[f"reference_{index}"] = y[:, 0]
        for h, p, ref in [(1.0, predicted[index*3+2], refs[index*3+2]), (0.5, pred[2], y[2, 0])]:
            row = dict(h_mm=h, diffusivity=d, fno_edge_mm=width(p, h),
                       solver_edge_mm=width(ref, h), **score(p, ref))
            print(row)
            results["year_3"].append(row)
    np.savez_compressed(folder / "fine.npz", **fine)
    (folder / "replay.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    replay(Path(sys.argv[1]))
