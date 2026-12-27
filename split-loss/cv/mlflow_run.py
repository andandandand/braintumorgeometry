"""Initialize or verify and finish the pilot on the host's private MLflow server."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import tempfile
import time

from mlflow import MlflowClient
from mlflow.entities import Metric

EXPERIMENT = "BrainTumorGeometry / 3D U-Net 5-fold pilot"
ARTIFACTS = ("summary.json", "paired.png", "training.png", "verification.json", "compute.json")


def init(client, root):
    ex = client.get_experiment_by_name(EXPERIMENT)
    eid = ex.experiment_id if ex else client.create_experiment(EXPERIMENT)
    with (root/"run.json").open("x") as f:
        parent = client.create_run(eid, run_name="BraTS 2023 • WT • 4 losses × 5 folds",
                                   tags={"study": "exploratory development pilot",
                                         "dataset": "BraTS 2023 GLI", "task": "whole tumor"})
        json.dump(dict(experiment=eid, parent=parent.info.run_id), f)


def aggregate(summary, compute):
    metrics = {}
    for group in ("arms", "vs_base", "split_minus"):
        for arm, scores in summary[group].items():
            for key, s in scores.items():
                stem = f"{group}.{arm}.{key}"
                for name in ("mean", "sd", "n", "wins"):
                    if s.get(name) is not None:
                        metrics[f"{stem}.{name}"] = s[name]
                if s["ci95"]:
                    metrics[stem+".low95"], metrics[stem+".high95"] = s["ci95"]
    for arm, row in compute.items():
        metrics.update({f"compute.{arm}.{k}": v for k, v in row.items()})
    return metrics


def finish(client, root, revision):
    state = json.loads((root/"tracking.json").read_text())
    parent, eid = state["parent"], state["experiment"]
    assert client.get_experiment(eid).name == EXPERIMENT
    assert state["complete"] and len(set(state["finished"])) == 20
    rs = client.search_runs([eid], filter_string=f"tags.`mlflow.parentRunId` = '{parent}'")
    assert len(rs) == 20 and {r.info.run_id for r in rs} == set(state["children"].values())
    events = [json.loads(line[6:]) for line in (root/"train.log").read_text().splitlines()
              if line.startswith("EVENT ")]
    folder = root/"report"
    verification = json.loads((folder/"verification.json").read_text())
    assert verification["replayed_masks"] == verification["recomputed_scores"] == 80
    assert verification["checkpoints"] == 20
    paths = [Path("split_loss.py")] + [Path("cv")/(f+".py") for f in
                                      ("data", "geometry", "metrics", "model", "train")]
    code = sha256(b"".join(p.read_bytes() for p in paths)).hexdigest()
    assert client.get_run(parent).data.params["code_sha256"] == code
    for run in rs:
        arm, fold = run.data.params["arm"], int(run.data.params["fold"])
        assert run.info.status == "FINISHED" and run.data.params["code_sha256"] == code
        assert state["children"][f"{arm}-{fold}"] == run.info.run_id
        relevant = [e for e in events if e.get("arm") == arm and e.get("fold") == fold]
        assert relevant[-1]["event"] == "end"
        for k, v in relevant[-1]["metrics"].items():
            if v is not None:
                assert math.isclose(run.data.metrics[k], v, abs_tol=1e-12)
        history = client.get_metric_history(run.info.run_id, "region_loss")
        assert sorted(m.step for m in history) == list(range(16, 513, 16))
        assert all(math.isfinite(m.value) for m in history)
        client.set_tag(run.info.run_id, "mlflow.source.git.commit", revision)
    summary = json.loads((folder/"summary.json").read_text())
    metrics = aggregate(summary, json.loads((folder/"compute.json").read_text()))
    metrics["verified_predictions"] = verification["replayed_masks"]
    now = time.time_ns()//1000000
    client.log_batch(parent, metrics=[Metric(k, float(v), now, 0) for k, v in metrics.items()])
    client.set_tag(parent, "mlflow.source.git.commit", revision)
    client.set_tag(parent, "mlflow.note.content",
                   "20 development patients. Final checkpoints after 512 updates at 2 mm. "
                   "Native 1 mm scores. Paired case intervals are conditional on these fits. "
                   "See aggregate/paired.png and aggregate/training.png. All 80 masks replayed. "
                   "Only aggregate artifacts are logged. Private checkpoints remain on the Spark.")
    for name in ARTIFACTS:
        client.log_artifact(parent, str(folder/name), "aggregate")
    with tempfile.TemporaryDirectory() as tmp:
        for name in ARTIFACTS:
            downloaded = Path(client.download_artifacts(parent, "aggregate/"+name, tmp))
            assert downloaded.read_bytes() == (folder/name).read_bytes()
    actual = client.get_run(parent).data.metrics
    assert actual["completed_runs"] == 20
    assert all(math.isclose(actual[k], v, abs_tol=1e-12) for k, v in metrics.items())
    client.set_terminated(parent, status="FINISHED")
    assert client.get_run(parent).info.status == "FINISHED"
    print(f"Verified 20 children, {len(metrics)} summary metrics and {len(ARTIFACTS)} artifacts in {parent}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("init", "finish"))
    cli.add_argument("root", type=Path)
    cli.add_argument("--revision")
    opts = cli.parse_args()
    if opts.action == "init":
        init(MlflowClient(), opts.root)
    elif opts.revision:
        finish(MlflowClient(), opts.root, opts.revision)
    else:
        cli.error("--revision is required to finish")
