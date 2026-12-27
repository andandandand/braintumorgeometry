"""Forward aggregate CV events from train.log to an existing MLflow parent run."""
import argparse
import json
import time
from pathlib import Path

from mlflow import MlflowClient
from mlflow.entities import Metric, Param


def save(path, state):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2) + "\n")
    tmp.replace(path)


def log_metrics(client, run, values, ts, step, replay):
    metrics = []
    for key, value in values.items():
        if value is None:
            continue
        # A previous process may have exited after MLflow accepted the batch.
        if replay and any(m.timestamp == ts and m.step == step
                          for m in client.get_metric_history(run, key)):
            continue
        metrics.append(Metric(key, float(value), ts, step))
    if metrics:
        client.log_batch(run, metrics=metrics, synchronous=True)


def ingest(client, state, event, replay):
    kind, ts = event["event"], event["ts"]
    parent, experiment = state["parent"], state["experiment"]
    if kind == "complete":
        state["complete"] = True
        return
    if kind == "config":
        state["params"] = event["params"]
        client.log_batch(parent, params=[Param(k, str(v)) for k, v in state["params"].items()],
                         synchronous=True)
        return

    arm, fold = event["arm"], str(event["fold"])
    key = f"{arm}-{fold}"
    children = state["children"]
    if kind == "start":
        tags = {"mlflow.parentRunId": parent, "arm": arm, "fold": fold}
        if replay and key not in children:
            query = " AND ".join(f"tags.`{k}` = '{v}'" for k, v in tags.items())
            found = client.search_runs([experiment], filter_string=query, max_results=2)
            if len(found) > 1:
                raise ValueError(f"multiple MLflow children for {key}")
            if found:
                children[key] = found[0].info.run_id
        if key not in children:
            run = client.create_run(experiment, start_time=ts, tags=tags,
                                    run_name=f"{arm} / fold {fold}")
            children[key] = run.info.run_id
        params = {**state["params"], **event["params"]}
        client.log_batch(children[key], params=[Param(k, str(v)) for k, v in params.items()],
                         synchronous=True)
        return

    if kind not in ("step", "end"):
        raise ValueError(f"unknown CV event {kind!r}")
    run = children[key]
    log_metrics(client, run, event["metrics"], ts, event["step"], replay)
    if kind == "end" and key not in state["finished"]:
        client.set_terminated(run, status="FINISHED", end_time=ts)
        state["finished"].append(key)
        n = len(state["finished"])
        log_metrics(client, parent, {"completed_runs": n}, ts, n, replay)
        print(f"Finished {key} ({n} runs)", flush=True)


def track(root, follow):
    run = json.loads((root / "run.json").read_text())
    path = root / "tracking.json"
    state = dict(parent=run["parent"], experiment=run["experiment"], offset=0,
                 children={}, finished=[], complete=False)
    if path.exists():
        state = json.loads(path.read_text())
        if any(state[k] != run[k] for k in ("parent", "experiment")):
            raise ValueError("tracking.json belongs to a different MLflow run")
    client = MlflowClient()
    log = root / "train.log"
    while not state["complete"]:
        if log.exists():
            with log.open("rb") as stream:
                if log.stat().st_size < state["offset"]:
                    raise ValueError("train.log was truncated")
                stream.seek(state["offset"])
                while (line := stream.readline()).endswith(b"\n"):
                    if not line.startswith(b"EVENT "):
                        continue
                    event = json.loads(line[6:])
                    # Checkpoint before and after each request to detect interrupted writes.
                    replay = state.get("pending", False)
                    state["pending"] = True
                    save(path, state)
                    ingest(client, state, event, replay)
                    state.update(pending=False, offset=stream.tell())
                    save(path, state)
                    if state["complete"]:
                        return
        if not follow:
            return
        time.sleep(2)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--follow", action="store_true")
    args = cli.parse_args()
    track(args.root, args.follow)
