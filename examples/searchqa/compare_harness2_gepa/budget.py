"""Post-hoc budget audit and fairness validator for the SearchQA smoke comparison.

This module never modifies ``corsi/kernel/evaluation/evaluator.py``. It reads the
committed archive (``evaluation_recorded`` events and their report artifacts),
the run report ``planned`` counts, the worker usage ledger and the model request
log, then decides whether the paired comparison is valid. Any budget overrun,
scope drift, dataset hash mismatch or ledger inconsistency invalidates the pair
and refuses a win/loss ranking.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from corsi.kernel.evaluation.evaluation_records import EvaluationRecorder
from corsi.kernel.assembly import recipe_identity_path
from corsi.report.reporting import read_report
from corsi.substrate.storage.archive import Archive
from corsi.substrate.metering.llm_meter import UsageRecorder

MAX_TARGET_EVALS = 32
MAX_WORKER_REQUESTS = 32
MAX_KNOWN_TOKENS = 200_000
PROMPT_PATH = "prompts/system.md"
EXPECTED_SMOKE_SHA256 = "4620a1d3af83e37a0e95b72bb89c869fa161a9346ded0cdb3f60f7c3f235d2ad"


def _read_jsonl(path: Path):
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def smoke_sha256(smoke_data: Path) -> str:
    """Hash the supplied smoke table after normalizing CRLF to LF (ADR pin)."""
    raw = Path(smoke_data).read_bytes()
    return hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest()


def _control_attempts(run_dir: Path) -> set[str]:
    control = set()
    for row in _read_jsonl(run_dir / "archive.jsonl"):
        event = row.get("event") or {}
        if event.get("kind") == "attempt_started" and event.get("metadata", {}).get("control"):
            attempt = event.get("attempt_id")
            if attempt:
                control.add(attempt)
    return control


def _evaluation_items(run_dir: Path, run_id: str, evaluation_id: str):
    archive = Archive(run_dir, run_id, read_only=True)
    facts = EvaluationRecorder(archive).load(evaluation_id)
    for fact in reversed(facts):
        if fact.get("kind") == "report":
            return fact["report"].get("items", [])
    return []


def _run_config(run_dir: Path) -> dict:
    identity_file = run_dir / recipe_identity_path()
    if identity_file.is_file():
        return json.loads(identity_file.read_text(encoding="utf-8")).get("config", {})
    return {}


def audit_arm(run_dir: Path, *, arm: str, expected_scope=(PROMPT_PATH,)) -> dict:
    """Audit one arm's real consumption and scope from its committed archive."""
    run_dir = Path(run_dir)
    reasons: list[str] = []
    report = read_report(run_dir)
    run_id = report["run_id"]
    control = _control_attempts(run_dir)

    target_evals = 0
    train_val_evals = 0
    test_evals = 0
    per_evaluation = []
    for evaluation in report["evaluations"]:
        planned = int(evaluation.get("planned") or 0)
        split = evaluation.get("split")
        target_evals += planned
        if split in ("train", "val"):
            train_val_evals += planned
        elif split == "test":
            test_evals += planned
        per_evaluation.append(
            dict(
                evaluation_id=evaluation["evaluation_id"],
                split=split,
                planned=planned,
                snapshot_id=evaluation.get("snapshot_id"),
                complete=evaluation.get("complete"),
            )
        )

    archive_target_calls = sum(
        int(e.get("planned") or 0) for e in report["evaluations"]
    )
    target_call_rows = _read_jsonl(run_dir / "target-calls.jsonl")
    if len(target_call_rows) != archive_target_calls:
        reasons.append(
            f"target-call ledger mismatch: archive planned {archive_target_calls} "
            f"but target-calls.jsonl has {len(target_call_rows)}"
        )

    usage = report.get("usage") or {}
    worker_requests = 0
    control_worker_requests = 0
    worker_tokens = 0
    archive = Archive(run_dir, run_id, read_only=True)
    for fact in UsageRecorder(archive).facts():
        context = fact.get("context") or {}
        if context.get("purpose") != "worker_usage":
            continue
        count = int(fact.get("call_count") or 0)
        worker_requests += count
        worker_tokens += int((fact.get("usage") or {}).get("known_tokens") or 0)
        if context.get("attempt_id") in control:
            control_worker_requests += count

    model_log = _read_jsonl(run_dir.parent / "model.jsonl")
    if len(model_log) != worker_requests:
        reasons.append(
            f"worker-request ledger mismatch: usage ledger {worker_requests} "
            f"but model.jsonl has {len(model_log)}"
        )

    scope_ok = True
    scope_cfg = _run_config(run_dir).get("scope") or {}
    editable = scope_cfg.get("editable") or []
    if list(editable) != list(expected_scope):
        scope_ok = False
        reasons.append(f"scope drift: editable={editable!r}, expected {list(expected_scope)!r}")

    if train_val_evals > MAX_TARGET_EVALS:
        reasons.append(f"Train+Val target evals {train_val_evals} exceed budget {MAX_TARGET_EVALS}")
    if worker_requests > MAX_WORKER_REQUESTS:
        reasons.append(f"worker requests {worker_requests} exceed budget {MAX_WORKER_REQUESTS}")
    if worker_tokens > MAX_KNOWN_TOKENS:
        reasons.append(f"worker known tokens {worker_tokens} exceed cap {MAX_KNOWN_TOKENS}")

    return dict(
        arm=arm,
        run_id=run_id,
        valid=not reasons,
        reasons=reasons,
        train_val_target_evals=train_val_evals,
        test_target_evals=test_evals,
        total_target_evals=target_evals,
        worker_requests=worker_requests,
        control_worker_requests=control_worker_requests,
        worker_known_tokens=worker_tokens,
        known_tokens_total=int(usage.get("known_tokens") or 0),
        scope_ok=scope_ok,
        per_evaluation=per_evaluation,
        control_attempts=sorted(control),
    )


def audit_pair(
    harness2_run: Path,
    gepa_run: Path,
    *,
    smoke_data: Path,
    expected_smoke_sha256: str = EXPECTED_SMOKE_SHA256,
    harness2_scope=(PROMPT_PATH,),
    gepa_scope=(PROMPT_PATH,),
) -> dict:
    """Audit both arms and the shared dataset; invalidate the pair on any breach."""
    reasons: list[str] = []
    actual_sha = smoke_sha256(smoke_data)
    if actual_sha != expected_smoke_sha256:
        reasons.append(f"smoke dataset SHA-256 mismatch: {actual_sha} != {expected_smoke_sha256}")

    h2 = audit_arm(harness2_run, arm="harness2", expected_scope=harness2_scope)
    gepa = audit_arm(gepa_run, arm="gepa", expected_scope=gepa_scope)
    if not h2["valid"]:
        reasons.extend(f"harness2: {r}" for r in h2["reasons"])
    if not gepa["valid"]:
        reasons.extend(f"gepa: {r}" for r in gepa["reasons"])

    return dict(
        valid=not reasons,
        reasons=reasons,
        smoke_sha256=actual_sha,
        expected_smoke_sha256=expected_smoke_sha256,
        budgets=dict(
            max_train_val_target_evals=MAX_TARGET_EVALS,
            max_worker_requests=MAX_WORKER_REQUESTS,
            max_worker_known_tokens=MAX_KNOWN_TOKENS,
        ),
        arms=dict(harness2=h2, gepa=gepa),
    )


def sealed_test_counts(run_dir: Path) -> dict:
    """Count Sealed Test evaluations per frozen snapshot (must be exactly once)."""
    run_dir = Path(run_dir)
    report = read_report(run_dir)
    counts: dict[str, int] = {}
    for evaluation in report["evaluations"]:
        if evaluation.get("split") == "test":
            snapshot = evaluation.get("snapshot_id")
            counts[snapshot] = counts.get(snapshot, 0) + 1
    return counts
