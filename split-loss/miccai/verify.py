"""Reconcile private trajectories, checkpoint states and prediction digests."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import torch

from miccai import data, model, train, track


def load(path):
    return json.loads(path.read_bytes())


def match_streams(reference, replay, before, after):
    train.same(before, after)
    steps = list(range(1, len(reference)+1))
    train.same(steps, [e["step"] for e in reference])
    train.same(steps, [e["step"] for e in replay])
    train.same([e["metrics"] for e in reference], [e["metrics"] for e in replay])
    if len(before) != len(reference) or not reference:
        raise ValueError("Incomplete patch stream")


def verify_resume(root):
    a, b, c = [root / k for k in ("continuous", "interrupted", "resumed")]
    ref, start, end = [load(p / "result.json") for p in (a, b, c)]
    traces = [load(p / "trace.json") for p in (a, b, c)]
    match_streams(ref["history"], start["history"] + end["history"],
                  traces[0], traces[1] + traces[2])
    if not (len(traces[1]) == end["params"]["start_step"] == 6 and
            len(traces[0]) == len(set(json.dumps(t) for t in traces[0])) == 12):
        raise ValueError("Unexpected checkpoint boundary or repeated crop sequence")
    states = [train.read(p / "state.pt") for p in (a, b, c)]
    train.same(states[0], states[2])
    if (states[0]["step"] != 12 or states[1]["step"] != 6
            or states[1]["scheduler"]["last_epoch"] != 6):
        raise ValueError("Wrong saved training step")
    train.same(states[1]["config"], states[2]["config"])
    return dict(resume_exact=1, matched_updates=12, matched_crops=24,
                resumed_updates=6, checkpoint_step=6)


def replay_overfit(root, cohort):
    folder = root / "overfit"
    report = load(folder / "result.json")
    train.seed_all(train.SEED)
    net = model.UNet().to("cuda", memory_format=torch.channels_last_3d)
    opt, sched = train.optimizer(net, train.SCHEDULE)
    step = train.restore(folder / "state.pt", net, opt, sched,
                         train.config(cohort, train.SEED, True))
    x, y, trace = train.on_device(train.fixed_batch(cohort, train.SEED))
    train.same(load(folder / "trace.json"), [trace])
    scores = train.measure(net, x, y)
    result = dict(min_patch_dice=scores.min().item(), patch_dice=scores.mean().item(),
                  completed_step=step)
    if result["min_patch_dice"] < .95 or any(report["metrics"][k] != v for k,v in result.items()):
        raise ValueError("Saved patch scores did not reproduce")
    return result


def compare_predictions(root):
    regular = load(root / "inference/signatures.json")
    blind = load(root / "images_only/signatures.json")
    if len(regular) != 20 or len({v["prob"] for v in regular}) != 20:
        raise ValueError("Incomplete or repeated volume predictions")
    train.same(regular, blind)
    return dict(identical_probabilities=20, identical_masks=20, identical_grids=20)


def verify(root):
    cohort = data.Cohort("/input")
    checks = verify_resume(root)
    checks.update(replay_overfit(root, cohort))
    checks.update(compare_predictions(root))
    stages = (*train.STAGES, "inference", "images_only")
    runs = [load(root / name / "result.json") for name in stages]
    if any(r["name"] != k or r["status"] != "FINISHED" for r, k in zip(runs, stages)):
        raise ValueError("Missing or incomplete stage")
    checks["peak_gib"] = max(r["metrics"]["peak_gib"] for r in runs)
    params = dict(seed=train.SEED, patch=96, batch_size=2, spacing_mm=1,
                  channels=[32, 64, 128, 256], normalization="instance",
                  optimizer="AdamW", lr=train.LR, weight_decay=train.DECAY,
                  schedule_steps=train.SCHEDULE, precision="BF16 autocast",
                  device=torch.cuda.get_device_name(), torch=str(torch.__version__),
                  cuda=torch.version.cuda, image_id=os.environ["IMAGE_ID"],
                  code_sha256=train.code_hash(), split="development",
                  loss="Dice + BCE", deterministic=True)
    aggregate = dict(params=params, metrics=checks, runs=runs)
    track.sanitize(aggregate)
    hashes = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
              for stage in stages for p in sorted((root / stage).iterdir()) if p.is_file()}
    receipt = dict(manifest=cohort.manifest_sha256, files=hashes)
    for name, value in (("aggregate.json", aggregate), ("receipt.json", receipt)):
        path = root / name
        if path.exists():
            train.same(load(path), value)
        else:
            train.record(path, value)
    print(json.dumps(checks, sort_keys=True))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--resume-only", action="store_true")
    args = cli.parse_args()
    root = Path("/out")
    if args.resume_only:
        print(json.dumps(verify_resume(root)))
    else:
        verify(root)
