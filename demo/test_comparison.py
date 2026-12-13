"""Automated pytest verification suite for the Base vs Harness² vs Co-RSI demo comparison."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from corsi.contracts.models import FileChange, ScopeSpec
from corsi.substrate.storage.scope_guard import ScopeGuard
from demo.common.agent import ReconciliationAgent
from demo.common.tasks import TASKS, score_deliverable
from demo.compare_experiment import CORSI_RECIPE, SEED_HARNESS, run_comparison
from demo.harness2_approach.engine import Harness2Engine


@pytest.fixture(scope="module")
def comparison_bundle(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict]:
    """Run the full head-to-head experiment once per module (includes real Co-RSI subprocesses)."""
    out_dir = tmp_path_factory.mktemp("demo_compare")
    report = asyncio.run(run_comparison(output_dir=out_dir, mode="offline", k=1))
    return out_dir, report


def test_baseline_exhibits_procedural_failures() -> None:
    """Seed openJiuwen agent skips secondary sources and scripts/verify.py, scoring 0.00."""
    task = TASKS[0]
    agent = ReconciliationAgent().configure({"harness_dir": str(SEED_HARNESS), "llm_mode": "offline"})
    result = asyncio.run(agent.invoke(task.public_payload()))
    score, reasons = score_deliverable(task, result["deliverable"])

    assert len(result["trace"]["loaded_sources"]) == 1
    assert len(result["trace"]["available_sources"]) == 3
    assert result["deliverable"]["verified_by_script"] is False
    assert score == 0.0
    assert any("scripts/verify.py" in r for r in reasons)


def test_harness2_sequential_recursion_without_ground_truth(tmp_path: Path) -> None:
    """Harness² sequential k=2 improves Base 0.00 -> 1.00 using strictly public inputs."""
    engine = Harness2Engine(base_harness_dir=SEED_HARNESS, work_root=tmp_path / "h2_seq", llm_mode="offline")
    public_input = TASKS[0].public_payload()
    assert "expected_total" not in public_input
    assert "expected_variance" not in public_input

    report = asyncio.run(engine.run_task(public_input, k=2, recursion_mode="sequential"))
    ref_score, _ = score_deliverable(TASKS[0], report.reference_result["deliverable"])
    final_score, _ = score_deliverable(TASKS[0], report.final_result["deliverable"])

    assert report.total_rollouts == 8
    assert ref_score == 0.0
    assert final_score == 1.0
    assert report.library_entry is not None
    assert report.library_entry.experience_path.is_file()


def test_corsi_scope_guard_blocks_readonly_agent_yaml() -> None:
    """Co-RSI ScopeGuard must reject any attempt to mutate readonly `agent.yaml`."""
    import yaml

    raw = yaml.safe_load(CORSI_RECIPE.read_text(encoding="utf-8"))
    guard = ScopeGuard(
        ScopeSpec(
            editable_globs=tuple(raw["scope"]["editable"]),
            readonly_globs=tuple(raw["scope"]["readonly"]),
            no_access_globs=tuple(raw["scope"]["no_access"]),
        )
    )
    allowed_violations = guard.violations([FileChange(path="skills/reconcile/SKILL.md", kind="modified")])
    blocked_violations = guard.violations([FileChange(path="agent.yaml", kind="modified")])

    assert allowed_violations == ()
    assert len(blocked_violations) == 1
    assert blocked_violations[0].path == "agent.yaml"


def test_comparison_scores_and_generalization(comparison_bundle: tuple[Path, dict]) -> None:
    """All evolved methods must beat Base on Val and unseen Held-out Test splits."""
    out_dir, report = comparison_bundle
    methods = {m["name"]: m for m in report["methods"]}

    base = methods["Base (Seed Harness)"]
    h2_online = methods["Harness² Online (Test-time k=1)"]
    h2_zero_probe = methods["Harness² Library-Reuse (Zero-Probe, k=1)"]
    corsi = methods["Co-RSI (Managed Pipeline)"]

    assert base["train_score"] == 0.0
    assert base["val_score"] == 0.0
    assert base["test_score"] == 0.0

    for evolved in (h2_online, h2_zero_probe, corsi):
        assert evolved["val_score"] == 1.0
        assert evolved["test_score"] == 1.0
        assert evolved["test_score"] > base["test_score"]

    # Output artifacts exist and parse cleanly.
    json_report = json.loads((out_dir / "comparison_report.json").read_text(encoding="utf-8"))
    md_report = (out_dir / "comparison_report.md").read_text(encoding="utf-8")
    assert len(json_report["methods"]) == 4
    assert "Held-out Test 得分" in md_report


def test_comparison_paradigm_tradeoffs_and_governance(comparison_bundle: tuple[Path, dict]) -> None:
    """Verify structural trade-offs: inference rollout cost, library reuse, Scope, and resume idempotency."""
    _, report = comparison_bundle
    methods = {m["name"]: m for m in report["methods"]}

    h2_online = methods["Harness² Online (Test-time k=1)"]
    h2_zero_probe = methods["Harness² Library-Reuse (Zero-Probe, k=1)"]
    corsi = methods["Co-RSI (Managed Pipeline)"]

    # Trade-off 1: Online Harness² pays 4x test-time rollouts; Co-RSI & Zero-Probe pay 1x at inference.
    assert h2_online["inference_rollouts_per_task"] == 4
    assert h2_zero_probe["inference_rollouts_per_task"] == 1
    assert corsi["inference_rollouts_per_task"] == 1
    assert h2_online["total_inference_tokens"] > corsi["total_inference_tokens"]

    # Trade-off 2: Harness² requires zero ground truth and demonstrates Level-2 library reuse across tasks.
    assert h2_online["requires_ground_truth"] is False
    h2_details = report["details"]["harness2"]
    assert h2_details["reused_by_task"]["q3-summit"] == []
    assert "entry-001-q3-summit" in h2_details["reused_by_task"]["cloud-migration"]
    assert len(h2_details["reused_by_task"]["global-launch"]) >= 1

    # Trade-off 3: Co-RSI enforces Gate promotion, readonly Scope preservation, and idempotent resume.
    assert corsi["requires_ground_truth"] is True
    corsi_details = report["details"]["corsi"]
    assert corsi_details["attempt_status"] == "promoted"
    assert corsi_details["baseline_val"] == 0.0
    assert corsi_details["candidate_val"] == 1.0
    assert corsi_details["audit_test_score"] == 1.0
    assert corsi_details["readonly_agent_yaml_preserved"] is True
    assert corsi_details["scope_blocks_readonly_tamper"] is True
    assert corsi_details["resume_idempotent"] is True
