"""Replay the three-arm pilot from checked MRI bytes, without loading labels."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from cv.data import folds

ROOT = Path("/out")
ARMS = ("base", "global", "split")
STEPS, WARM = 512, 64
NATIVE = (155, 240, 240)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def validate_traces(traces):
    require(set(traces) == set(ARMS), "Missing or unexpected loss arm")
    base = traces["base"]
    for arm, h in traces.items():
        require(h.shape == (STEPS, 4) and np.isfinite(h).all(), "Invalid history")
        require(np.array_equal(h[:WARM], base[:WARM]), "Different warm-ups")
        require(np.array_equal(h[:, 3], base[:, 3]), "Different empty-target histories")
        require(np.isin(h[:, 3], [0., .5, 1.]).all(), "Invalid target fraction")
        require((h[:, 2] >= 0).all() and (h[WARM:, 2] > 0).any(), "Missing gradients")
        require((h[:WARM, 1] == 0).all(), "Unexpected warm-up geometry")
        require(bool((h[WARM:, 1] > 0).any()) == (arm != "base"), "Wrong auxiliary history")
    require((base[:, 1] == 0).all(), "Unexpected baseline geometry")


def verify_mask(prob, saved, shape=NATIVE):
    require(prob.shape == saved.shape == shape and saved.dtype == np.bool_, "Invalid mask grid")
    require(np.isfinite(prob).all() and prob.min() >= 0 and prob.max() <= 1, "Invalid prediction")
    require(np.array_equal(prob >= .5, saved), "Checkpoint replay changed the mask")


def load_state(path, step, model):
    import torch

    state = torch.load(path, map_location="cpu", weights_only=True)
    require(state["step"] == step, "Wrong checkpoint step")
    model.load_state_dict(state["model"], strict=True)
    require(all(torch.isfinite(v).all() for v in state["model"].values()), "Nonfinite weights")
    moments = state["optimizer"]["state"]
    require(len(moments) == len(list(model.parameters())), "Incomplete optimizer state")
    for part in moments.values():
        require(part["step"].item() == step, "Optimizer step mismatch")
        require(all(torch.isfinite(part[k]).all() for k in ("exp_avg", "exp_avg_sq")),
                "Nonfinite AdamW moments")
    return state["model"]


def replay():
    import torch
    from cv.model import UNet, infer
    from miccai.data import Cohort

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    cohort = Cohort("/input", cache_size=1)
    cfg = json.loads((ROOT / "config.json").read_text())
    split = folds()
    expected = dict(arms=list(ARMS), folds=[[tr, h] for tr, h in split], steps=STEPS,
                    warm=WARM, ramp=48, calibration_batches=32, gradient_ratio=.1,
                    spacing_mm=1, patch=64, levels=5, threshold=.5, seed_start=17,
                    manifest_hash=cohort.manifest_sha256)
    require(all(cfg[k] == v for k, v in expected.items()), "Pilot configuration mismatch")
    sources = {"split_loss.py", "boundary/train.py", "cv/train.py", "cv/data.py",
               "cv/model.py", "cv/geometry.py", "miccai/data.py"}
    require(set(cfg["source"]) == sources, "Incomplete training provenance")
    for src in sources:
        require(hashlib.sha256(Path(src).read_bytes()).hexdigest() == cfg["source"][src],
                "Source changed since training")
    require(len(cohort) == 20 and sorted(i for _, h in split for i in h) == list(range(20)),
            "Expected one holdout per patient")
    model = UNet().to("cuda", memory_format=torch.channels_last_3d).eval()
    n = fits = 0
    for fold, (train, hold) in enumerate(split, 1):
        require(len(hold) == 4 and sorted(train + hold) == list(range(20)), "Patient overlap")
        dirs = {a: ROOT / f"f{fold}_{a}" for a in ARMS}
        validate_traces({a: np.load(d / "history.npy") for a, d in dirs.items()})
        warm = load_state(ROOT / f"warm_{fold}.pt", WARM, model)
        # The same four MRI tensors go to all three networks. No labels or distance maps.
        # Match the training loader's worker-thread MRI normalization.
        # On the Spark, main-thread normalization can produce different
        # values even before half conversion. Keep the mask check bit-exact.
        def image_only(index):
            return cohort.get(index, labels=False).image.clamp_(-5, 5).half()
        with ThreadPoolExecutor(4) as pool:
            images = {i: x.cuda() for i, x in zip(hold, pool.map(image_only, hold))}
        medians = None
        for arm, folder in dirs.items():
            fit = json.loads((folder / "fit.json").read_text())
            require((fit["fold"], fit["arm"], fit["seed"], fit["train"], fit["held_out"])
                    == (fold, arm, 16+fold, train, hold), "Fit metadata mismatch")
            med = fit["median_norms"]
            require(set(med) == set(ARMS) and all(0 < x < math.inf for x in med.values()),
                    "Invalid gradient calibration")
            require(medians is None or med == medians, "Different calibrations in fold")
            medians = med
            weight = 0. if arm == "base" else .1 * med["base"] / med[arm]
            require(math.isclose(weight, fit["weight"], rel_tol=1e-6), "Loss weight mismatch")
            require({p.name for p in folder.glob("pred_*.npz")} ==
                    {f"pred_{i:02d}.npz" for i in hold}, "Prediction set mismatch")
            final = load_state(folder / "final.pt", STEPS, model)
            require(any(not torch.equal(v, warm[k]) for k, v in final.items()), "Untrained fit")
            fits += 1
            for i, image in images.items():
                prob = infer(model, image, patch=64).cpu().numpy()
                with np.load(folder / f"pred_{i:02d}.npz") as archive:
                    verify_mask(prob, archive["mask"])
                n += 1
        print(f"Verified {fits} fits and {n} native-grid masks", flush=True)
    require((fits, n) == (15, 60), "Incomplete replay")
    audit = dict(checkpoints=fits, histories=fits, shared_warmups=5, replayed_masks=n,
                 held_out_patients=len(cohort), native_shape=list(NATIVE),
                 labels_loaded=False, exact_mask_match=True)
    (ROOT / "verification.json").write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit), flush=True)


if __name__ == "__main__":
    replay()
