"""SearchQA smoke replay: Harness2 vs GEPA closed loop, reproducibility, negatives."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tests.support.paths import PROJECT

COMPARE = PROJECT / "examples" / "searchqa" / "compare_harness2_gepa" / "compare.py"

pytestmark = pytest.mark.replay_e2e


def _run_replay(output_dir: Path, seed: int = 0):
    from examples.searchqa.compare_harness2_gepa.compare import run_replay

    return run_replay(output_dir, seed=seed)


def test_searchqa_smoke_replay_closed_loop(tmp_path):
    report = _run_replay(tmp_path / "compare")
    assert report["mode"] == "replay"
    assert report["dataset"]["counts"] == dict(train=6, val=3, test=3)
    assert report["dataset"]["smoke_sha256"] == report["dataset"]["expected_smoke_sha256"]
    assert report["maturity"]["harness2"] == "Experimental"
    assert report["audit"]["valid"] is True, report["audit"]["reasons"]
    assert report["ranking_refused"] is False
    assert report["ranking"] in ("harness2", "gepa", "tie")
    for arm in ("harness2", "gepa"):
        a = report["arms"][arm]
        assert a["test"]["count"] == 3
        assert report["audit"]["arms"][arm]["train_val_target_evals"] <= 32
        assert report["audit"]["arms"][arm]["worker_requests"] <= 32
    assert report["root"]["test"]["count"] == 3
    assert (tmp_path / "compare" / "report.json").is_file()
    assert (tmp_path / "compare" / "report.md").is_file()


def test_searchqa_smoke_replay_reproducible_same_seed(tmp_path):
    first = _run_replay(tmp_path / "a", seed=7)
    second = _run_replay(tmp_path / "b", seed=7)
    for arm in ("harness2", "gepa"):
        assert first["arms"][arm]["selected_version"] == second["arms"][arm]["selected_version"]
        assert first["arms"][arm]["test"]["per_question"] == second["arms"][arm]["test"]["per_question"]
    assert first["paired_difference"] == second["paired_difference"]
    assert first["ranking"] == second["ranking"]


def test_searchqa_smoke_report_deviation_and_sealed_once(tmp_path):
    report = _run_replay(tmp_path / "compare")
    text = report["deviation_statement"]
    for token in ("GAP-004", "GAP-006", "GAP-008", "Sealed Test", "不宣称复现"):
        assert token in text
    assert report["sealed_test_once"] is True
    md = (tmp_path / "compare" / "report.md").read_text(encoding="utf-8")
    assert "GAP-004" in md and "33.3pp" in md


def test_searchqa_smoke_negative_scope_drift(tmp_path):
    from examples.searchqa.compare_harness2_gepa import budget

    _run_replay(tmp_path / "compare")
    result = budget.audit_pair(
        tmp_path / "compare" / "harness2" / "run",
        tmp_path / "compare" / "gepa" / "run",
        smoke_data=PROJECT / "examples" / "searchqa" / "smoke_data.jsonl",
        harness2_scope=("prompts/system.md", "tools/helper.py"),
    )
    assert result["valid"] is False
    assert any("scope drift" in reason for reason in result["reasons"])


def test_searchqa_smoke_negative_data_sha(tmp_path):
    from examples.searchqa.compare_harness2_gepa import budget

    _run_replay(tmp_path / "compare")
    bad = tmp_path / "bad_smoke.jsonl"
    bad.write_bytes((PROJECT / "examples" / "searchqa" / "smoke_data.jsonl").read_bytes() + b"\n")
    result = budget.audit_pair(
        tmp_path / "compare" / "harness2" / "run",
        tmp_path / "compare" / "gepa" / "run",
        smoke_data=bad,
    )
    assert result["valid"] is False
    assert any("SHA-256 mismatch" in reason for reason in result["reasons"])


def test_searchqa_smoke_negative_over_budget(tmp_path, monkeypatch):
    from examples.searchqa.compare_harness2_gepa import budget

    _run_replay(tmp_path / "compare")
    monkeypatch.setattr(budget, "MAX_TARGET_EVALS", 0)
    result = budget.audit_pair(
        tmp_path / "compare" / "harness2" / "run",
        tmp_path / "compare" / "gepa" / "run",
        smoke_data=PROJECT / "examples" / "searchqa" / "smoke_data.jsonl",
    )
    assert result["valid"] is False
    assert any("exceed budget" in reason for reason in result["reasons"])


def test_searchqa_live_missing_key_rejected_before_request(tmp_path):
    env = dict(os.environ)
    for name in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "MODEL_NAME", "WORKER_MODEL_NAME"):
        env.pop(name, None)
    proc = subprocess.run(
        [sys.executable, str(COMPARE), "--mode", "live", "--output-dir", str(tmp_path / "live")],
        cwd=PROJECT,
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode != 0
    assert "OPENAI_API_KEY" in (proc.stderr + proc.stdout)
    assert not (tmp_path / "live" / "harness2" / "run" / "archive.jsonl").exists()
