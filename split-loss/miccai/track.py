"""Publish an aggregate M06 ledger from the host, with resumable MLflow readback."""
import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import tempfile


EXPERIMENT = "BrainTumorGeometry / M06 full-resolution pipeline"
STAGE = r"(overfit|continuous|interrupted|resumed|inference|images_only)(?:[_-]?[0-9]+)?"
NUMERIC = {"seed", "patch", "batch_size", "spacing_mm", "lr", "weight_decay",
           "schedule_steps", "updates", "start_step", "overlap", "threshold", "window_batch"}
TEXT = {"normalization", "optimizer", "precision", "device", "torch", "cuda", "stage", "loss"}
PRIVATE = re.compile(r"brats|gli[-_]|credential|password|token|secret|private|api[_-]?key|"
                     r"patient[_-]?[0-9]|subject[_-]?[0-9]|case[_-]?[0-9]", re.I)


def require(ok, message="unexpected M06 aggregate field or value"):
    if not ok:
        raise ValueError(message)


def numeric(value):
    return type(value) in (int, float) and math.isfinite(value)


def params(items):
    result = {}
    for k, v in items.items():
        if k in {"patch", "channels"} and isinstance(v, list):
            require(1 <= len(v) <= 4 and all(type(i) is int and i > 0 for i in v))
            v = ",".join(map(str, v))
        elif k in NUMERIC:
            require(numeric(v))
        elif k == "channels":
            require(re.fullmatch(r"[0-9, x-]+", str(v)))
        elif k in {"augment", "deterministic"}:
            require(v in (True, False, "true", "false", "True", "False"))
        elif k == "split":
            require(v == "development")
        elif k in {"code_sha256", "image_id"}:
            require(isinstance(v, str) and re.fullmatch(r"(sha256:)?[0-9a-f]{64}", v))
        else:
            require(k in TEXT and isinstance(v, str) and not PRIVATE.search(v)
                    and re.fullmatch(r"[a-zA-Z0-9_ .,+:()=-]{1,100}", v)
                    and not re.search(r"[A-Za-z0-9]{32,}", v))
        result[k] = v
    return result


def metrics(items):
    result = {}
    for k, v in items.items():
        require(re.fullmatch(r"[a-z][a-z0-9_]{0,80}", k) and not PRIVATE.search(k)
                and (numeric(v) or type(v) is bool))
        result[k] = float(v)
    return result


def sanitize(source):
    """Reject unknown fields before creating runs. Do not copy arbitrary JSON files."""
    require(set(source) == {"params", "metrics", "runs"} and source["runs"])
    runs = []
    for row in source["runs"]:
        require(set(row) == {"name", "start_ms", "end_ms", "status", "params", "metrics", "history"})
        name, start, end = row["name"], row["start_ms"], row["end_ms"]
        require(re.fullmatch(STAGE, name) and not any(r["name"] == name for r in runs))
        require(type(start) is int and type(end) is int and 0 < start <= end)
        require(row["status"] in ("FINISHED", "FAILED"))
        history, steps = [], {}
        for point in row["history"]:
            require(set(point) == {"step", "ts", "metrics"})
            ts, step = point["ts"], point["step"]
            require(type(step) is int and step >= 0 and type(ts) is int and start <= ts <= end)
            values = metrics(point["metrics"])
            for key in values:
                require(steps.get(key, -1) < step, "non-increasing curve steps")
                steps[key] = step
            history.append(dict(step=step, ts=ts, metrics=values))
        runs.append(dict(name=name, start_ms=start, end_ms=end, status=row["status"],
                         params=params(row["params"]), metrics=metrics(row["metrics"]), history=history))
    return dict(params=params(source["params"]), metrics=metrics(source["metrics"]), runs=runs)


def curves(row):
    """A final summary repeating the last sample must not create a duplicate point."""
    result = {}
    for point in row["history"]:
        for k, value in point["metrics"].items():
            result.setdefault(k, []).append((point["step"], point["ts"], value))
    for k, value in row["metrics"].items():
        pts = result.setdefault(k, [])
        if not pts or pts[-1][2] != value:
            pts.append((pts[-1][0] + 1 if pts else 0, row["end_ms"], value))
    return result


def read_curve(client, rid, key):
    return sorted((m.step, m.timestamp, m.value) for m in client.get_metric_history(rid, key))


def send(client, run, row, expected_params, Metric, Param):
    rid = run.info.run_id
    expected = curves(row)
    if run.info.status == "RUNNING":
        pending = []
        for key, pts in expected.items():
            previous = read_curve(client, rid, key) if key in run.data.metrics else []
            require(previous == pts[:len(previous)], "MLflow history differs from ledger")
            pending.extend(Metric(key, value, ts, step) for step, ts, value in pts[len(previous):])
        missing = [Param(k, v) for k, v in expected_params.items() if k not in run.data.params]
        for offset in range(0, max(1, len(pending)), 500):
            client.log_batch(rid, metrics=pending[offset:offset+500],
                             params=missing if offset == 0 else [], synchronous=True)
    actual = client.get_run(rid)
    require(actual.data.params == expected_params, "MLflow parameter mismatch")
    require(actual.data.metrics == {k: pts[-1][2] for k, pts in expected.items()},
            "MLflow summary mismatch")
    for k, pts in expected.items():
        require(read_curve(client, rid, k) == pts, "MLflow curve mismatch")


def artifact(client, rid, content, write):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "aggregate.json"
        if write:
            path.write_bytes(content)
            client.log_artifact(rid, str(path), "aggregate")
        destination = Path(tmp) / "readback"
        destination.mkdir()
        downloaded = client.download_artifacts(rid, "aggregate/aggregate.json", str(destination))
        require(Path(downloaded).read_bytes() == content, "MLflow artifact mismatch")


def save(path, state):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as tmp:
        json.dump(state, tmp, sort_keys=True)
    os.replace(tmp.name, path)


def publish(client, root, revision, Metric, Param):
    require(re.fullmatch(r"[a-f0-9]{40}", revision), "expected a full source revision")
    report = sanitize(json.loads((root / "aggregate.json").read_bytes()))
    content = (json.dumps(dict(revision=revision, **report), sort_keys=True, indent=2) + "\n").encode()
    group = sha256(content).hexdigest()
    receipt = root / "tracking.json"
    previous = json.loads(receipt.read_bytes()) if receipt.exists() else None
    if previous:
        require(previous["digest"] == group, "tracking receipt belongs to a different ledger")
    ex = client.get_experiment_by_name(EXPERIMENT)
    eid = ex.experiment_id if ex else client.create_experiment(EXPERIMENT)
    state = dict(experiment=eid, digest=group, children={})
    # Recover even when MLflow accepted create_run but the host lost its receipt.
    if previous:
        require(previous["experiment"] == eid, "wrong MLflow experiment")
        ids = {"parent": previous["parent"], **previous["children"]}
        found = {key: client.get_run(rid) for key, rid in ids.items()}
    else:
        found = {}
        for run in client.search_runs([eid], filter_string=f"tags.m06_group = '{group}'"):
            key = run.data.tags["m06_stage"]
            require(key not in found, "duplicate MLflow run")
            found[key] = run
    runs = report["runs"]
    status = {re.fullmatch(STAGE, row["name"])[1]: row["status"] for row in runs}
    parent = dict(name="parent", start_ms=min(r["start_ms"] for r in runs),
                  end_ms=max(r["end_ms"] for r in runs), params={}, metrics=report["metrics"],
                  history=[], status="FAILED" if "FAILED" in status.values() else "FINISHED")
    require(found.keys() <= {r["name"] for r in [parent, *runs]}, "unknown MLflow run")
    for row in [parent, *runs]:
        key = row["name"]
        tags = {"m06_group": group, "m06_stage": key, "mlflow.source.git.commit": revision}
        if key != "parent":
            tags["mlflow.parentRunId"] = state["parent"]
        run = found.get(key)
        if run is None:
            run = client.create_run(eid, start_time=row["start_ms"], tags=tags,
                                    run_name="M06 · 1 mm development verification" if key == "parent" else key)
        rid = run.info.run_id
        require(run.info.experiment_id == eid and run.info.start_time == row["start_ms"]
                and tags.items() <= run.data.tags.items(), "MLflow provenance mismatch")
        if key == "parent":
            state["parent"] = rid
            continue
        state["children"][key] = rid
    save(receipt, dict(**state, verified=False))
    # Finish the parent last, after every child has passed readback.
    for row in [*runs, parent]:
        key = row["name"]
        run = client.get_run(state["parent"] if key == "parent" else state["children"][key])
        rid = run.info.run_id
        config = {**report["params"], **row["params"]}
        send(client, run, row, {k: str(v) for k, v in config.items()}, Metric, Param)
        if key == "parent":
            artifact(client, rid, content, run.info.status == "RUNNING")
        if run.info.status == "RUNNING":
            client.set_terminated(rid, status=row["status"], end_time=row["end_ms"])
        info = client.get_run(rid).info
        require(info.status == row["status"] and info.end_time == row["end_ms"],
                "MLflow run status or end time mismatch")
    state["verified"] = True
    save(receipt, state)
    return state


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--revision", required=True)
    args = cli.parse_args()
    from mlflow import MlflowClient
    from mlflow.entities import Metric, Param

    os.umask(0o077)
    result = publish(MlflowClient(), args.root, args.revision, Metric, Param)
    print(json.dumps({k: result[k] for k in ("experiment", "parent", "children")}))
