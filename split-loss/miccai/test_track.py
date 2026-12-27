"""Synthetic MLflow round trip. No server, scans or MLflow install required."""
from collections import namedtuple
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from miccai import track


REVISION = "a" * 40
Metric = namedtuple("Metric", "key value timestamp step")
Param = namedtuple("Param", "key value")


def report():
    return dict(params={"seed": 17, "split": "development", "device": "NVIDIA GB10",
                        "channels": [32, 64, 128, 256], "image_id": "sha256:" + "a"*64},
                metrics={"checks": 2}, runs=[
                    dict(name=name, start_ms=1000, end_ms=3000, status=status,
                         params={"patch": 96}, metrics={"dice": 0.96, "elapsed_s": 2},
                         history=[{"ts": 1100, "step": 1, "metrics": {"dice": 0.15}},
                                  {"ts": 2100, "step": 2, "metrics": {"dice": 0.96}}])
                    for name, status in [("overfit", "FAILED"), ("overfit_2", "FINISHED")]])


@pytest.mark.parametrize("bad", [
    {"subject": 1}, {"seed": "not a number"}, {"device": "/private/data"},
    {"loss": "BraTS-GLI-synthetic"}, {"code_sha256": "secret"},
])
def test_reject_private_parameters(bad):
    source = report()
    source["runs"][0]["params"].update(bad)
    with pytest.raises(ValueError):
        track.sanitize(source)


def test_reject_nonaggregate_metrics_and_unknown_metadata():
    for bad in ({"dice": float("nan")}, {"score": "0.9"}, {"patient_1": 0.8},
                {"test/path": 1}, {"dice": [1, 2]}):
        source = report()
        source["runs"][0]["history"][0]["metrics"] = bad
        with pytest.raises(ValueError):
            track.sanitize(source)
    source = report()
    source["runs"][1]["note"] = "do not log"
    with pytest.raises(ValueError):
        track.sanitize(source)
    source = report()
    source["runs"][0]["history"][1]["step"] = 1
    with pytest.raises(ValueError):
        track.sanitize(source)


class Client:
    def __init__(self):
        self.runs, self.curves, self.files = {}, {}, {}

    def get_experiment_by_name(self, name):
        return SimpleNamespace(experiment_id="1")

    def search_runs(self, experiment_ids, filter_string, **kwargs):
        return list(self.runs.values())

    def create_run(self, experiment_id, start_time, tags, run_name):
        rid = str(len(self.runs) + 1)
        info = SimpleNamespace(run_id=rid, status="RUNNING", start_time=start_time,
                               experiment_id=experiment_id)
        data = SimpleNamespace(tags=tags, metrics={}, params={})
        self.runs[rid] = SimpleNamespace(info=info, data=data)
        return self.runs[rid]

    def get_run(self, run_id):
        return self.runs[run_id]

    def log_batch(self, run_id, metrics=(), params=(), **kwargs):
        data = self.get_run(run_id).data
        data.params.update({p.key: p.value for p in params})
        for m in metrics:
            self.curves.setdefault((run_id, m.key), []).append(m)
            data.metrics[m.key] = m.value

    def get_metric_history(self, run_id, key):
        return self.curves.get((run_id, key), [])

    def set_terminated(self, run_id, status, end_time):
        info = self.get_run(run_id).info
        info.status, info.end_time = status, end_time

    def log_artifact(self, run_id, local_path, artifact_path):
        self.files[run_id, artifact_path + "/" + Path(local_path).name] = Path(local_path).read_bytes()

    def download_artifacts(self, run_id, path, dst_path):
        p = Path(dst_path) / "retrieved.json"
        p.write_bytes(self.files[run_id, path])
        return str(p)


def test_resume_upload_and_verify(tmp_path):
    client = Client()
    (tmp_path / "aggregate.json").write_text(json.dumps(report()))
    (tmp_path / "unused.pt").write_bytes(b"private")

    def run():
        return track.publish(client, tmp_path, REVISION, Metric, Param)

    receipt = run()
    assert receipt == json.loads((tmp_path / "tracking.json").read_text())
    assert len(client.runs) == 3 and len(client.files) == 1
    parent = receipt["parent"]
    assert client.get_run(parent).info.status == "FINISHED"
    failed, ok = (receipt["children"][name] for name in ("overfit", "overfit_2"))
    assert client.get_run(failed).info.status == "FAILED"
    assert client.get_run(ok).data.tags["mlflow.parentRunId"] == parent
    assert client.get_run(ok).data.params["patch"] == "96"
    assert client.get_run(ok).data.params["seed"] == "17"
    assert client.get_run(ok).info.end_time == 3000
    assert b"private" not in next(iter(client.files.values()))
    assert run() == receipt
    assert len(client.runs) == 3 and len(client.curves[ok, "dice"]) == 2
    (tmp_path / "tracking.json").unlink()
    assert run() == receipt  # Lost the local receipt after successful upload.
    client.curves[ok, "dice"][0] = Metric("dice", 0.1, 1100, 1)
    with pytest.raises(ValueError):
        run()


def test_interrupted_upload_uses_saved_ids_and_checks_artifact(tmp_path):
    class Broken(Client):
        interrupt = True

        def log_batch(self, run_id, metrics=(), params=(), **kwargs):
            if self.interrupt:
                self.interrupt = False
                super().log_batch(run_id, metrics=metrics[:1], params=params)
                raise ConnectionError
            super().log_batch(run_id, metrics=metrics, params=params)

    client = Broken()
    (tmp_path / "aggregate.json").write_text(json.dumps(report()))
    with pytest.raises(ConnectionError):
        track.publish(client, tmp_path, REVISION, Metric, Param)
    receipt = json.loads((tmp_path / "tracking.json").read_text())
    assert not receipt["verified"]
    assert {**receipt, "verified": True} == track.publish(client, tmp_path, REVISION, Metric, Param)
    assert len(client.runs) == 3
    assert len(client.curves[receipt["children"]["overfit"], "dice"]) == 2
    client.files[receipt["parent"], "aggregate/aggregate.json"] = b"corrupt"
    with pytest.raises(ValueError, match="artifact"):
        track.publish(client, tmp_path, REVISION, Metric, Param)
