"""Audit paired training, replay all checkpoints and recompute native-grid scores."""
import json
import math

import numpy as np
import torch

from cv.data import CACHE, ROOT, folds, restore
from cv.metrics import evaluate
from cv.model import UNet, infer
from cv.train import ARMS, STEPS, WARM, RAMP


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def validate_events(events):
    require(events[-1]["event"] == "complete", "No completion marker")
    series, results, weights = {}, {}, {}
    for e in events:
        kind = e["event"]
        if kind in ("config", "complete"):
            continue
        key = (e["fold"], e["arm"])
        if kind == "start":
            p = e["params"]
            require(key not in series and p["seed"] == key[0]+16, "Duplicate or wrong seed")
            weights[key] = p["weight"]
            require((weights[key] == 0 if key[1] == "base" else weights[key] > 0),
                    "Missing auxiliary weight")
            series[key] = []
        elif kind == "step":
            m, step = e["metrics"], e["step"]
            require(step == 16*(1+len(series[key])), "Missing or duplicate training step")
            require(all(map(math.isfinite, m.values())), "Nonfinite metric")
            w = weights[key] * min(1., max(0., (step-WARM)/RAMP))
            require(math.isclose(m["aux_weight"], w), "Weight ramp mismatch")
            series[key].append(m)
        elif kind == "end":
            require(key not in results and len(series[key])*16 == STEPS == e["step"],
                    "Incomplete or repeated fit")
            results[key] = e["metrics"]
        else:
            raise ValueError("Unexpected event")
    expected = {(f, a) for f in range(1, 6) for a in ARMS}
    require(expected == set(results) == set(series), "Expected all 20 fits")
    for (fold, arm), s in series.items():
        b = series[fold, "base"]
        require(s[:WARM//16] == b[:WARM//16], "Warm-up mismatch")
        require(all(a["empty_target_fraction"] == z["empty_target_fraction"]
                    for a, z in zip(s, b)), "Mismatched target streams")
    return series, results


def read_log(root):
    return [json.loads(line[6:]) for line in (root/"train.log").read_text().splitlines()
            if line.startswith("EVENT ")]


def replay():
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    series, results = validate_events(read_log(ROOT))
    net = UNet().to("cuda", memory_format=torch.channels_last_3d).eval()
    checked = 0
    for fold, (_, hold) in enumerate(folds(), 1):
        for arm in ARMS:
            out = ROOT/f"f{fold}_{arm}"
            state = torch.load(out/"final.pt", map_location="cpu", weights_only=True)
            require(state["step"] == STEPS, "Wrong checkpoint")
            net.load_state_dict(state["model"])
            require(all(torch.isfinite(t).all() for t in state["model"].values()), "Bad weights")
            scores = json.loads((out/"scores.json").read_text())
            require(sorted(r["index"] for r in scores) == hold, "Holdout mismatch")
            for r in scores:
                i = r["index"]
                image = torch.from_numpy(np.load(CACHE/f"{i:02d}_image.npy")).cuda()
                p = infer(net, image)
                require(torch.isfinite(p).all(), "Incomplete inference coverage")
                fresh = (restore(p, (155, 240, 240)) >= .5).cpu().numpy()
                with np.load(out/f"pred_{i:02d}.npz") as f:
                    saved = f["mask"]
                require(np.array_equal(saved, fresh), "Checkpoint replay changed the mask")
                target = np.load(CACHE/f"{i:02d}_native.npy")
                require(dict(index=i, **evaluate(saved, target)) == r, "Score mismatch")
                checked += 1
            for metric in scores[0]:
                if metric == "index":
                    continue
                v = [r[metric] for r in scores if r[metric] is not None]
                expected = sum(v) if metric == "empty" else np.mean(v) if v else None
                require(results[fold, arm][metric] == expected, "Reported fold score mismatch")
        print(f"Verified {checked} held-out predictions")
    audit = dict(checkpoints=len(series), replayed_masks=checked, recomputed_scores=checked,
                 matched_warmups=True, complete_step_histories=True, native_shape=[155, 240, 240])
    dest = ROOT/"report"
    dest.mkdir(exist_ok=True)
    (dest/"verification.json").write_text(json.dumps(audit, indent=2))


if __name__ == "__main__":
    replay()
