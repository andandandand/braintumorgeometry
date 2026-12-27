"""Log aggregate diagnostics separately from the original 20 training runs."""
import argparse
import json
import math
from pathlib import Path
import tempfile

import mlflow
from mlflow import MlflowClient


def flatten(node, prefix=""):
    for k, v in node.items():
        name = (prefix+"."+k if prefix else k).replace(" ", "_")
        if isinstance(v, dict):
            yield from flatten(v, name)
        elif isinstance(v, (int, float)):
            yield name, float(v)
        else:
            raise ValueError(f"Unexpected non-aggregate value in {name}")


def log(root, revision):
    c = MlflowClient()
    folder = root/"cases"
    parent = json.loads((root/"run.json").read_text())
    source = c.get_run(parent["parent"])
    assert source.info.status == "FINISHED" and source.data.metrics["verified_predictions"] == 80
    path = folder/"aggregate.json"
    data = json.loads(path.read_text())
    assert data["cases"] == sum(data["groups"].values()) == 20
    assert set(data) == {"cases", "groups", "means", "contrasts", "joint_wins"}
    for a in ("base", "aligned", "split"):
        for key in ("dice", "surface_dice_2mm", "hd95_mm"):
            assert math.isclose(data["means"][a][key], source.data.metrics[f"arms.{a}.{key}.mean"])
    results = dict(flatten(data))
    with mlflow.start_run(experiment_id=parent["experiment"],
                          run_name="Post hoc geometry · paired wins and failures",
                          tags={"source_run_id": source.info.run_id, "stage": "analysis",
                                "mlflow.source.git.commit": revision,
                                "mlflow.note.content": "Post hoc analysis of 60 predictions from three arms. "
                                "The removal check uses ground truth. Local occupancy uses voxel surfaces. "
                                "The offline case atlas is private. No masks or case scores are logged."}) as run:
        mlflow.log_params(dict(arms="base, aligned, split", spacing_mm=1, connectivity=26,
                               far_mm=5, radii_mm="4,8", grids=3, field_mm=256,
                               finest_parent_mm=8, comparison="paired Dice",
                               attribution="exact three-factor Shapley decomposition"))
        mlflow.log_metrics(results)
        mlflow.log_artifact(str(path), "aggregate")
        rid = run.info.run_id
        saved = c.get_run(rid).data.metrics
        assert all(math.isclose(saved[k], v, abs_tol=1e-12) for k, v in results.items())
        with tempfile.TemporaryDirectory() as tmp:
            copy = Path(c.download_artifacts(rid, "aggregate/aggregate.json", tmp))
            assert copy.read_bytes() == path.read_bytes()
    assert c.get_run(rid).info.status == "FINISHED"
    print("Verified", len(results), "metrics and aggregate artifact in", rid)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--revision", required=True)
    opt = cli.parse_args()
    log(opt.root, opt.revision)
