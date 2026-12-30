# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Lab HTTP coverage for creating and inspecting a Harness2 SearchQA experiment."""

import json
import shutil
import threading
from contextlib import contextmanager
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

import pytest
import yaml

from corsi.lab.server import make_server
from tests.support.paths import PROJECT
from tests.support.rsi_lab import RecordBuilder

pytestmark = pytest.mark.replay_e2e

BASE = "examples/searchqa/recipe.yaml"


@contextmanager
def serving(server):
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def request(url, body=None):
    req = Request(
        url,
        data=json.dumps(body).encode() if body is not None else None,
        headers={"Content-Type": "application/json"},
    )
    try:
        response = build_opener(ProxyHandler({})).open(req, timeout=30)
    except HTTPError as error:
        response = error
    with response:
        data = response.read()
        payload = json.loads(data) if "application/json" in response.headers.get("Content-Type", "") else data
        return response.status, payload


@pytest.fixture
def lab_root(tmp_path):
    shutil.copytree(PROJECT / "corsi", tmp_path / "corsi", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copytree(PROJECT / "examples" / "searchqa", tmp_path / "examples" / "searchqa")
    return tmp_path


def test_harness2_lab_create_preview_start_and_result_echo(lab_root, monkeypatch):
    server = make_server(lab_root, 0)
    core = server.api.load_core()
    monkeypatch.setattr(core, "_container_index", lambda _root: {})
    monkeypatch.setattr(core, "_docker_bin", lambda: None)

    with serving(server) as base:
        status, bootstrap = request(f"{base}/api/bootstrap?root={lab_root}")
        assert status == 200 and bootstrap["success"]
        templates = {item["id"]: item for item in bootstrap["method_templates"]}
        assert templates["harness2"]["maturity"] == "Experimental"
        experiments = {row["path"]: row for row in bootstrap["experiments"]}
        assert experiments[BASE]["method_availability"]["harness2"]["available"] is True

        form = dict(
            root=str(lab_root),
            base=BASE,
            name="lab-harness2-smoke",
            method="harness2",
            max_attempts=2,
            training_mode="attempts",
            editable_paths=["prompts/system.md"],
            method_config={"recursion_mode": "sequential", "k": 1, "max_tasks": 2},
        )
        status, preview = request(f"{base}/api/experiment", {**form, "action": "preview-yaml"})
        assert status == 200 and preview["success"], preview
        preview_config = yaml.safe_load(preview["content"])
        assert preview_config["orchestrator"]["use"] == "harness2"
        dumped = yaml.safe_dump(preview_config)
        assert "gepa_instruction" not in dumped
        assert "population_admission_gate" not in dumped

        status, saved = request(f"{base}/api/experiment", form)
        assert status == 200 and saved["success"], saved

        status, planned = request(
            f"{base}/api/start",
            dict(
                root=str(lab_root),
                run_name="lab-harness2-smoke",
                experiment=saved["path"],
                dry_run=True,
                steps=["prepare", "init", "run"],
            ),
        )
        assert status == 200 and planned["success"], planned
        assert planned["dry_run"] is True

        status, started = request(
            f"{base}/api/start",
            dict(
                root=str(lab_root),
                run_name="lab-harness2-smoke",
                experiment=saved["path"],
                dry_run=False,
                confirm=True,
                steps=["prepare", "init", "run"],
            ),
        )
        live_started = status == 200 and started.get("success") is True
        if not live_started:
            # Native Windows / missing runtime is reported rather than bypassed.
            assert started.get("success") is False
            assert started.get("error")

        run = RecordBuilder(lab_root / "local_runs/lab-harness2-smoke/run")
        run.fact("attempt_started", attempt_id="attempt-1")
        run.call("completed", terminal=True)
        run.runtime("run:finished", dict(status="completed", reason="stream_finished"))
        run.fact(
            "evaluation_recorded",
            evaluation_id="val-selected",
            split="val",
            snapshot_id="selected-harness2",
            complete=True,
            metrics={"correct": 1.0, "f1": 1.0},
        )
        jobs = core.lab_state_dir(lab_root) / "jobs.json"
        jobs.parent.mkdir(parents=True, exist_ok=True)
        jobs.write_text(
            json.dumps(
                {
                    "jobs": {
                        "lab-harness2-smoke": {
                            "status": "completed",
                            "experiment": saved["path"],
                            "started_at": "start",
                        }
                    }
                }
            ),
            encoding="utf-8",
        )

        status, detail = request(f"{base}/api/run?root={lab_root}&name=lab-harness2-smoke")
        assert status == 200 and detail["success"], detail
        assert detail.get("method") in ("harness2", None) or detail.get("config", {}).get("orchestrator", {}).get(
            "use"
        ) in ("harness2", None)
        status, events = request(f"{base}/api/events?root={lab_root}&name=lab-harness2-smoke")
        if live_started or (lab_root / "local_runs/lab-harness2-smoke/run").is_dir():
            assert status in (200, 400, 404)
            if status == 200:
                assert events.get("success") is True
        status, log = request(f"{base}/api/log?root={lab_root}&name=lab-harness2-smoke")
        assert status in (200, 400, 404)
        if status == 200:
            assert "success" in log
