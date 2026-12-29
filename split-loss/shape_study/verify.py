"""Audit matched geometry runs and replay final checkpoints without labels."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from boundary.verify import NATIVE, STEPS, WARM, load_state, require, verify_mask
from cv.data import folds

ARMS = ("split", "curvature", "roughness")
SOURCES = {"split_loss.py", "boundary/train.py", "cv/train.py", "cv/data.py",
           "cv/model.py", "cv/geometry.py", "miccai/data.py", "shape_study/train.py",
           "shape_study/losses.py"}


@dataclass(frozen=True)
class Study:
    """Independent expectations for a matched study, never inferred from its output."""
    arms: tuple[str, ...]
    calibration: tuple[str, ...]
    sources: frozenset[str]
    prior_arms: tuple[str, ...] | None = None


SHAPE = Study(ARMS, ("base", *ARMS), frozenset(SOURCES))


def validate_traces(traces, *, study=SHAPE):
    require(set(traces) == set(study.arms), "Missing or unexpected loss arm")
    shared = traces["split"]
    for h in traces.values():
        require(h.shape == (STEPS, 4) and np.isfinite(h).all(), "Invalid history")
        require(np.array_equal(h[:WARM], shared[:WARM]), "Different warm-ups")
        require(np.array_equal(h[:, 3], shared[:, 3]), "Different empty-target histories")
        # One of two patches is always centered on foreground.
        require(np.isin(h[:, 3], [0., .5]).all(), "Invalid empty-target fraction")
        require((h[:, 2] >= 0).all() and (h[WARM:, 2] > 0).any(), "Missing gradients")
        require((h[:WARM, 1] == 0).all(), "Unexpected warm-up geometry")
        require((h[WARM:, 1] >= 0).all() and (h[WARM:, 1] > 0).any(), "Inactive geometry")


def validate_fit(fit, fold, arm, train, hold, medians, *, study=SHAPE):
    require((fit["fold"], fit["arm"], fit["seed"], fit["train"], fit["held_out"])
            == (fold, arm, 16 + fold, train, hold), "Fit metadata mismatch")
    med = fit["median_norms"]
    require(set(med) == set(study.calibration) and all(0 < x < math.inf for x in med.values()),
            "Invalid gradient calibration")
    require(medians is None or med == medians, "Different calibrations in fold")
    expected = .1 * med["base"] / med[arm]
    require(math.isclose(expected, fit["weight"], rel_tol=1e-6), "Loss weight mismatch")
    return med


def _protocol(arms, manifest_hash):
    return dict(arms=list(arms), folds=[[tr, h] for tr, h in folds()], steps=STEPS,
                warm=WARM, ramp=48, calibration_batches=32, gradient_ratio=.1,
                spacing_mm=1, patch=64, levels=5, threshold=.5, seed_start=17,
                manifest_hash=manifest_hash)


def validate_config(cfg, manifest_hash, code, *, study=SHAPE):
    expected = _protocol(study.arms, manifest_hash)
    require(all(cfg.get(k) == v for k, v in expected.items()), "Pilot configuration mismatch")
    require(set(cfg["source"]) == study.sources, "Incomplete training provenance")
    for src in study.sources:
        require(hashlib.sha256((code / src).read_bytes()).hexdigest() == cfg["source"][src],
                f"Source changed since training: {src}")


def compare_prior(root, prior, cfg, *, study=SHAPE):
    """Report differences against the old split arm separately from exact replay."""
    if not prior.exists():
        return None
    old = json.loads((prior / "config.json").read_text())
    require(all(old.get(k) == cfg[k] for k in ("manifest_hash", "folds")),
            "Prior pilot used a different cohort or fold assignment")
    if study.prior_arms is not None:
        expected = _protocol(study.prior_arms, cfg["manifest_hash"])
        require(all(old.get(k) == v for k, v in expected.items()), "Prior pilot protocol mismatch")
    exact = changed = n = 0
    for fold, (_, hold) in enumerate(folds(), 1):
        for i in hold:
            rel = f"f{fold}_split/pred_{i:02d}.npz"
            with np.load(root / rel) as current, np.load(prior / rel) as previous:
                a, b = current["mask"], previous["mask"]
            require(a.shape == b.shape and a.dtype == b.dtype == np.bool_, "Invalid prior grid")
            diff = int(np.count_nonzero(a != b))
            exact += diff == 0
            changed += diff
            n += 1
    return dict(masks=n, exact_matches=exact, changed_voxels=changed)


def replay(root=Path("/out"), prior=Path("/prior"), *, study=SHAPE):
    import torch
    from cv.model import UNet, infer
    from miccai.data import Cohort

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    cohort = Cohort("/input", cache_size=1)
    cfg = json.loads((root / "config.json").read_text())
    validate_config(cfg, cohort.manifest_sha256, Path(__file__).resolve().parents[1], study=study)
    split = folds()
    require(len(cohort) == 20 and sorted(i for _, h in split for i in h) == list(range(20)),
            "Expected one holdout per patient")
    model = UNet().to("cuda", memory_format=torch.channels_last_3d).eval()

    def image_only(index):
        return cohort.get(index, labels=False).image.clamp_(-5, 5).half()

    n = fits = 0
    for fold, (train, hold) in enumerate(split, 1):
        require(len(hold) == 4 and sorted(train + hold) == list(range(20)), "Patient overlap")
        dirs = {a: root / f"f{fold}_{a}" for a in study.arms}
        validate_traces({a: np.load(d / "history.npy") for a, d in dirs.items()}, study=study)
        warm = load_state(root / f"warm_{fold}.pt", WARM, model)
        # Match the four worker threads used for MRI normalization during fitting.
        with ThreadPoolExecutor(4) as pool:
            images = {i: x.cuda() for i, x in zip(hold, pool.map(image_only, hold))}
        medians = None
        for arm, folder in dirs.items():
            fit = json.loads((folder / "fit.json").read_text())
            medians = validate_fit(fit, fold, arm, train, hold, medians, study=study)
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
    require((fits, n) == (len(split) * len(study.arms), len(cohort) * len(study.arms)),
            "Incomplete replay")
    audit = dict(checkpoints=fits, histories=fits, shared_warmups=len(split), replayed_masks=n,
                 held_out_patients=len(cohort), native_shape=list(NATIVE),
                 labels_loaded=False, exact_mask_match=True,
                 prior_split=compare_prior(root, prior, cfg, study=study))
    (root / "verification.json").write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit), flush=True)


if __name__ == "__main__":
    replay()
