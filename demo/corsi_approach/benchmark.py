"""Co-RSI Benchmark contract implementation with strict Train/Val/Test split isolation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from corsi.contracts.benchmark import prepared_benchmark
from corsi.substrate.configuration import fields
from demo.common.tasks import TASKS, ReconciliationTask, score_deliverable


class ReconciliationBenchmark:
    """Scores openJiuwen ReconciliationAgent deliverables under Co-RSI's isolation rules.

    - Public artifacts contain only task inputs (project sources & prompt).
    - Private artifacts store grading rubrics (expected totals & variances), never sent to Target.
    - `grade()` publishes diagnostic `public_feedback` describing procedural gaps without leaking answers.
    """

    grading_timeout = 15
    retry_safe = True
    grader_id = "demo-reconciliation-grader-v1"
    runtime_id = "demo-reconciliation-runtime-v1"
    metrics = {
        "score": {
            "unit": "fraction",
            "direction": "maximize",
            "aggregation": "mean",
            "zero_is_failure": True,
        }
    }
    failure_scores = None

    @classmethod
    def resolve_config(cls, config: dict[str, Any], *, base_dir: Path) -> dict[str, Any]:
        return fields(config, {})

    @classmethod
    def prepare(cls, config: dict[str, Any], context: Any) -> dict[str, Any]:
        public_tasks = {t.task_id: t.public_payload() for t in TASKS}
        private_rubrics = {
            t.task_id: {
                "expected_total": t.expected_total,
                "expected_variance": t.expected_variance,
                "required_discrepancy_keys": list(t.required_discrepancy_keys),
            }
            for t in TASKS
        }
        public_ref = context.write_json("public/tasks.json", public_tasks)
        private_ref = context.write_json("private/rubrics.json", private_rubrics)

        task_records = [
            {
                "task_id": t.task_id,
                "content_id": f"reconciliation-{t.task_id}-v1",
                "split": t.split,
                "public_input": t.public_payload(),
            }
            for t in TASKS
        ]
        prepared = prepared_benchmark(
            tasks=task_records,
            public_artifacts=[public_ref],
            private_artifacts=[private_ref],
            grader_id=cls.grader_id,
            runtime_id=cls.runtime_id,
            metrics=cls.metrics,
            failure_scores=cls.failure_scores,
            execution={},
            grading={"rubrics": private_ref},
        )
        prepared["conditions"]["grading_metering"] = {"mode": "none", "no_model": True}
        return prepared

    @classmethod
    def create(cls, prepared: dict[str, Any], context: Any) -> ReconciliationBenchmark:
        rubric_ref = prepared["conditions"]["grading"]["rubrics"]
        rubrics = json.loads(context.read_artifact(rubric_ref).decode("utf-8"))
        return cls(rubrics)

    def __init__(self, rubrics: dict[str, dict[str, Any]]) -> None:
        self.rubrics = rubrics

    def grade(self, task: Any, output: dict[str, Any], *, timeout: float) -> dict[str, Any]:
        payload = output.get("payload") or {}
        deliverable = payload.get("deliverable", {}) if isinstance(payload, dict) else {}
        trace = payload.get("trace", {}) if isinstance(payload, dict) else {}

        rubric = self.rubrics[task.task_id]
        eval_task = ReconciliationTask(
            task_id=task.task_id,
            split=task.split,
            project_name=str(task.public_input.get("project_name", "")),
            request=str(task.public_input.get("request", "")),
            sources=dict(task.public_input.get("sources", {})),
            expected_total=int(rubric["expected_total"]),
            expected_variance=int(rubric["expected_variance"]),
            required_discrepancy_keys=tuple(rubric["required_discrepancy_keys"]),
        )
        score, raw_reasons = score_deliverable(eval_task, deliverable)

        # Build safe public_feedback for Diagnose/Optimize (NO expected answers leaked!).
        safe_diagnostics: list[str] = []
        loaded = trace.get("loaded_sources", [])
        available = trace.get("available_sources", [])
        if len(loaded) < len(available):
            safe_diagnostics.append(
                f"Only loaded {len(loaded)}/{len(available)} sources ({loaded}); "
                "enable guardrails/policy.yaml inventory_all_sources and update tools/guidance.md."
            )
        if not deliverable.get("discrepancies"):
            safe_diagnostics.append(
                "No cross-source discrepancies were detected; add cross-source reconciliation "
                "rules (labor_hours * hourly_rate + surcharges/rebates) in skills/reconcile/SKILL.md."
            )
        if not deliverable.get("verified_by_script"):
            safe_diagnostics.append(
                "Deliverable was not reopened and verified by scripts/verify.py; "
                "enable require_reopen_verify and require_structured_sections in guardrails/policy.yaml."
            )
        for reason in raw_reasons:
            if "missing memo sections" in reason:
                safe_diagnostics.append(reason)

        return {
            "scores": {"score": score},
            "artifacts": [],
            "public_feedback": {
                "loaded_sources_count": len(loaded),
                "available_sources_count": len(available),
                "verified_by_script": bool(deliverable.get("verified_by_script")),
                "diagnostics": safe_diagnostics,
            },
        }
