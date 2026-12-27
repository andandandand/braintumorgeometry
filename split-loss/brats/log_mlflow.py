"""Log aggregate results to a specified MLflow server. No patient panels or IDs."""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import mlflow
from mlflow import MlflowClient

EXPERIMENT = "BrainTumorGeometry / BraTS 2023 GLI"
PUBLIC_SUMMARIES = ("summary.csv","summary.json","environment.json","cohort.png")
METHODS = ("count","moments","aligned","split")


def metrics(s):
    out={k:s[k] for k in ("comparisons","subjects","matched_pairs","unique_pairs",
         "mirror_sorted_max_mm2","mirror_dice_median","lower_dice_after_reflecting_erosion",
         "identity_max","focal_peak_hit","focal_mean_changed_box_fraction")}
    for k in METHODS:
        for name,value in s["methods"][k].items():
            if isinstance(value,dict):
                out.update({f"{k}.{name}.{j}":v for j,v in value.items()})
            elif isinstance(value,list):
                suffix=["1mm","2mm","4mm"] if name=="focal_by_step" else ["centered","offset"]
                out.update({f"{k}.{name}.{j}":v for j,v in zip(suffix,value)})
            else:
                out[f"{k}.{name}"]=value
    for name in ("split_minus_count","split_minus_aligned","split_minus_moments",
                 "focal_finest_energy_in_changed_boxes"):
        out.update({f"{name}.{j}":v for j,v in s[name].items()})
    return out


def log(folder,uri,run_id=None,revision=None):
    mlflow.set_tracking_uri(uri)
    client=MlflowClient()
    s=json.loads((folder/"summary.json").read_text())
    assert s["subjects"]==20 and s["comparisons"]==960
    if not run_id:
        mlflow.set_experiment(EXPERIMENT)
    else:
        run=client.get_run(run_id)
        assert client.get_experiment(run.info.experiment_id).name==EXPERIMENT
    with mlflow.start_run(run_id=run_id,run_name=None if run_id else "BraTS whole-tumor perturbations") as run:
        run_id=run.info.run_id
        mlflow.log_params(dict(n_subjects=20,classes="whole tumor, labels 1|2|3",grid_size_mm=192,
            grid_levels=6,leaf_mm=3,kappa=0.5,q="2,3",huber_delta=1,eps=1e-6,delta=1e-4,
            perturbation_mm="1,2,4",axes="LR,AP,SI",n_origins=2,bootstrap_unit="subject",
            bootstrap_samples=10000,bootstrap_seed=2023,offset_zyx_mm="3,-5,7",erosion_mm=2,
            dilation_mm=2,smoothing_sd_mm=2,tie_tolerance=1e-12))
        mlflow.set_tags({"stage":"Verified evaluation","dataset":"BraTS 2023-GLI, syn51514132",
                         "gpu":json.loads((folder/"environment.json").read_text())["device"],
                         "tracking_scope":"Aggregate measurements only"})
        if revision:
            mlflow.set_tag("code_revision",revision)
        expected=metrics(s)
        mlflow.log_metrics(expected)
        for name in PUBLIC_SUMMARIES:
            mlflow.log_artifact(str(folder/name),"aggregate")
        with tempfile.TemporaryDirectory() as tmp:
            for name in PUBLIC_SUMMARIES:
                copy=Path(client.download_artifacts(run_id,"aggregate/"+name,tmp))
                assert hashlib.sha256(copy.read_bytes()).digest()==hashlib.sha256((folder/name).read_bytes()).digest()
        logged=client.get_run(run_id).data.metrics
        assert all(abs(logged[k]-v)<1e-12 for k,v in expected.items())
        print(f"Verified {len(expected)} metrics and {len(PUBLIC_SUMMARIES)} artifact digests in {run_id}")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path)
    cli.add_argument("--uri",required=True)
    cli.add_argument("--run-id")
    cli.add_argument("--revision")
    opts=cli.parse_args()
    log(opts.folder,opts.uri,opts.run_id,opts.revision)
