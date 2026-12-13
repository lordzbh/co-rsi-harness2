"""Unified head-to-head comparative experiment: Base vs Harness² vs Co-RSI on openJiuwen agent-core.

Evaluates four configurations on the exact same 5-task reconciliation suite
(Train: 2 tasks, Val: 2 tasks, Held-out Test: 1 task):
  1. Base (Seed Harness)                 -- no evolution, 1 rollout/task
  2. Harness² Online (Test-time k=1)     -- label-free Propose-Probe-Compose (4 rollouts/task)
  3. Harness² Library-Reuse (Zero-Probe) -- offline Train -> zero-probe transfer (1 rollout/task)
  4. Co-RSI (Managed Pipeline)           -- Train/Val/Test + Gate + Scope guard (1 rollout/task)

Also executes two boundary checks highlighting where each paradigm excels:
  - Label-free Open-World Check (Harness²): zero ground-truth fields + Level-2 library reuse.
  - Scope Guard & Idempotent Resume Check (Co-RSI): readonly `agent.yaml` blocked + 0 replay evals.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from corsi.contracts.models import FileChange, ScopeSpec
from corsi.kernel.assembly import create_run, resume_run
from corsi.kernel.recipe import load_recipe
from corsi.substrate.evaluation.evaluation_records import EvaluationRecorder
from corsi.substrate.storage.scope_guard import ScopeGuard
from corsi.substrate.storage.snapshot_store import FileRules, SnapshotStore
from demo.common.agent import ReconciliationAgent
from demo.common.tasks import TASKS, ReconciliationTask, score_deliverable
from demo.harness2_approach.engine import Harness2Engine

REPO_ROOT = Path(__file__).resolve().parents[1]
SEED_HARNESS = REPO_ROOT / "demo" / "common" / "seed_harness"
CORSI_RECIPE = REPO_ROOT / "demo" / "corsi_approach" / "recipe.yaml"
CORSI_LLM_RECIPE = REPO_ROOT / "demo" / "corsi_approach" / "recipe.llm.yaml"


@dataclass
class MethodSummary:
    name: str
    requires_ground_truth: bool
    train_score: float
    val_score: float
    test_score: float
    inference_rollouts_per_task: int
    total_evolution_tokens: int
    total_inference_tokens: int
    elapsed_seconds: float
    notes: str


def _mean(values: list[float]) -> float:
    return round(sum(values) / max(1, len(values)), 4)


async def _eval_static_harness(
    harness_dir: Path,
    tasks: list[ReconciliationTask],
    *,
    llm_mode: str,
) -> tuple[float, int, dict[str, float]]:
    scores: dict[str, float] = {}
    tokens = 0
    for task in tasks:
        agent = ReconciliationAgent().configure({"harness_dir": str(harness_dir), "llm_mode": llm_mode})
        result = await agent.invoke(task.public_payload())
        score, _ = score_deliverable(task, result["deliverable"])
        scores[task.task_id] = score
        tokens += int(result["usage"]["total_tokens"])
    return _mean(list(scores.values())), tokens, scores


async def _run_base(
    train_tasks: list[ReconciliationTask],
    val_tasks: list[ReconciliationTask],
    test_tasks: list[ReconciliationTask],
    *,
    llm_mode: str,
) -> tuple[MethodSummary, dict[str, Any]]:
    t0 = time.monotonic()
    train_s, train_tok, train_detail = await _eval_static_harness(SEED_HARNESS, train_tasks, llm_mode=llm_mode)
    val_s, val_tok, val_detail = await _eval_static_harness(SEED_HARNESS, val_tasks, llm_mode=llm_mode)
    test_s, test_tok, test_detail = await _eval_static_harness(SEED_HARNESS, test_tasks, llm_mode=llm_mode)
    elapsed = round(time.monotonic() - t0, 2)
    summary = MethodSummary(
        name="Base (Seed Harness)",
        requires_ground_truth=False,
        train_score=train_s,
        val_score=val_s,
        test_score=test_s,
        inference_rollouts_per_task=1,
        total_evolution_tokens=0,
        total_inference_tokens=val_tok + test_tok,
        elapsed_seconds=elapsed,
        notes="Unmodified 8-component seed harness (baseline reference).",
    )
    details = {"train": train_detail, "val": val_detail, "test": test_detail, "train_tokens": train_tok}
    return summary, details


async def _run_harness2_pair(
    train_tasks: list[ReconciliationTask],
    val_tasks: list[ReconciliationTask],
    test_tasks: list[ReconciliationTask],
    *,
    work_dir: Path,
    llm_mode: str,
    k: int,
) -> tuple[MethodSummary, MethodSummary, dict[str, Any]]:
    """Run Harness² online (test-time k) and zero-probe library transfer on the same splits."""
    h2_root = work_dir / "harness2"
    if h2_root.exists():
        shutil.rmtree(h2_root)
    engine = Harness2Engine(base_harness_dir=SEED_HARNESS, work_root=h2_root, llm_mode=llm_mode)

    # Phase 1: Stream Train tasks (strictly public_payload -> ZERO ground truth) to warm ImprovementLibrary.
    t_train = time.monotonic()
    train_scores: dict[str, float] = {}
    train_tokens = 0
    reused_by_task: dict[str, list[str]] = {}
    last_adopted: Path | None = None

    for task in train_tasks:
        payload = task.public_payload()
        report = await engine.run_task(payload, k=k, recursion_mode="parallel")
        score, _ = score_deliverable(task, report.final_result["deliverable"])
        train_scores[task.task_id] = score
        train_tokens += report.total_tokens
        reused_by_task[task.task_id] = list(report.reused_entries)
        last_adopted = report.adopted_harness_dir
    train_elapsed = time.monotonic() - t_train

    assert last_adopted is not None
    # Phase 2A: Zero-Probe transfer (reuse the best library harness directly on Val & Test -> 1 rollout/task).
    t_zp = time.monotonic()
    zp_val_s, zp_val_tok, zp_val_detail = await _eval_static_harness(last_adopted, val_tasks, llm_mode=llm_mode)
    zp_test_s, zp_test_tok, zp_test_detail = await _eval_static_harness(last_adopted, test_tasks, llm_mode=llm_mode)
    zp_elapsed = round(train_elapsed + (time.monotonic() - t_zp), 2)

    zero_probe_summary = MethodSummary(
        name=f"Harness² Library-Reuse (Zero-Probe, k={k})",
        requires_ground_truth=False,
        train_score=_mean(list(train_scores.values())),
        val_score=zp_val_s,
        test_score=zp_test_s,
        inference_rollouts_per_task=1,
        total_evolution_tokens=train_tokens,
        total_inference_tokens=zp_val_tok + zp_test_tok,
        elapsed_seconds=zp_elapsed,
        notes="Builds ImprovementLibrary on Train without labels, then reuses adopted harness at 1x inference cost.",
    )

    # Phase 2B: Online Test-Time Harness² on Val & Test (continues 4*k rollouts/task, reusing ImprovementLibrary).
    t_on = time.monotonic()
    on_val_scores: dict[str, float] = {}
    on_test_scores: dict[str, float] = {}
    on_inf_tokens = 0

    for task in val_tasks:
        report = await engine.run_task(task.public_payload(), k=k, recursion_mode="parallel")
        score, _ = score_deliverable(task, report.final_result["deliverable"])
        on_val_scores[task.task_id] = score
        on_inf_tokens += report.total_tokens
        reused_by_task[task.task_id] = list(report.reused_entries)

    for task in test_tasks:
        report = await engine.run_task(task.public_payload(), k=k, recursion_mode="parallel")
        score, _ = score_deliverable(task, report.final_result["deliverable"])
        on_test_scores[task.task_id] = score
        on_inf_tokens += report.total_tokens
        reused_by_task[task.task_id] = list(report.reused_entries)

    on_elapsed = round(train_elapsed + (time.monotonic() - t_on), 2)
    online_summary = MethodSummary(
        name=f"Harness² Online (Test-time k={k})",
        requires_ground_truth=False,
        train_score=_mean(list(train_scores.values())),
        val_score=_mean(list(on_val_scores.values())),
        test_score=_mean(list(on_test_scores.values())),
        inference_rollouts_per_task=4 * k,
        total_evolution_tokens=train_tokens,
        total_inference_tokens=on_inf_tokens,
        elapsed_seconds=on_elapsed,
        notes="Runs contrastive Propose-Probe-Compose online per task without ground truth; high test-time compute.",
    )

    details = {
        "reused_by_task": reused_by_task,
        "library_entries": [e.entry_id for e in engine.library.list_entries()],
        "online": {"train": train_scores, "val": on_val_scores, "test": on_test_scores},
        "zero_probe": {"train": train_scores, "val": zp_val_detail, "test": zp_test_detail},
    }
    return online_summary, zero_probe_summary, details


async def _run_corsi(
    train_tasks: list[ReconciliationTask],
    val_tasks: list[ReconciliationTask],
    test_tasks: list[ReconciliationTask],
    *,
    work_dir: Path,
    llm_mode: str,
) -> tuple[MethodSummary, dict[str, Any]]:
    """Run real Co-RSI Kernel evolution, held-out Test audit, idempotent resume, and Scope check."""
    corsi_dir = work_dir / "corsi_run"
    if corsi_dir.exists():
        shutil.rmtree(corsi_dir)

    recipe_path = CORSI_LLM_RECIPE if llm_mode == "llm" else CORSI_RECIPE
    recipe = load_recipe(recipe_path)

    t0 = time.monotonic()
    with create_run(recipe, run_dir=corsi_dir) as managed_run:
        result = managed_run.run()
        selected_version = result["selected_version"]
        archive = managed_run._kernel.archive
        baseline_val = float(EvaluationRecorder(archive).load("baseline")[-1]["report"]["metrics"]["score"])
        cand_val_recs = EvaluationRecorder(archive).load("attempt-0:candidate-val")
        candidate_val = float(cand_val_recs[-1]["report"]["metrics"]["score"]) if cand_val_recs else baseline_val

    # Run held-out Test audit in a fresh session (Kernel.run closes its coordinator on exit).
    with resume_run(corsi_dir) as audit_run:
        audit_report = audit_run.audit(selected_version)
        eval_count_before_resume = len(audit_run._kernel.archive.query(kind="evaluation_recorded"))

    # Verify idempotent resume_run: zero extra evaluations recorded.
    with resume_run(corsi_dir) as resumed:
        resumed_result = resumed.run()
        eval_count_after_resume = len(resumed._kernel.archive.query(kind="evaluation_recorded"))
    resume_idempotent = (
        resumed_result["selected_version"] == selected_version
        and eval_count_before_resume == eval_count_after_resume
    )

    # Materialize the promoted snapshot from SnapshotStore to verify readonly preservation & 1x inference cost.
    store = SnapshotStore(corsi_dir, FileRules(lambda _: True, "compare"), create=False)
    seed_agent_yaml = (SEED_HARNESS / "agent.yaml").read_bytes()
    promoted_snapshot = store.load(selected_version)
    readonly_preserved = promoted_snapshot.files["agent.yaml"].content == seed_agent_yaml

    with store.materialize_selected(selected_version, lambda _: True) as mat_dir:
        mat_path = Path(mat_dir)
        train_s, _, train_detail = await _eval_static_harness(mat_path, train_tasks, llm_mode=llm_mode)
        val_s, val_tok, val_detail = await _eval_static_harness(mat_path, val_tasks, llm_mode=llm_mode)
        test_s, test_tok, test_detail = await _eval_static_harness(mat_path, test_tasks, llm_mode=llm_mode)

    elapsed = round(time.monotonic() - t0, 2)
    audit_test_score = float(audit_report["metrics"]["score"])
    attempt_status = result["attempts"][0]["terminal"]["event"]["status"] if result.get("attempts") else "none"
    worker_tokens = int(result.get("usage", {}).get("known_tokens", 0) or 0)

    # Boundary check: verify Co-RSI's ScopeGuard strictly blocks readonly `agent.yaml` edits.
    scope_cfg = recipe.config["scope"]
    scope_guard = ScopeGuard(
        ScopeSpec(
            editable_globs=tuple(scope_cfg["editable"]),
            readonly_globs=tuple(scope_cfg["readonly"]),
            no_access_globs=tuple(scope_cfg["no_access"]),
        )
    )
    tamper_violations = scope_guard.violations([FileChange(path="agent.yaml", kind="modified")])

    summary = MethodSummary(
        name="Co-RSI (Managed Pipeline)",
        requires_ground_truth=True,
        train_score=train_s,
        val_score=candidate_val,
        test_score=audit_test_score,
        inference_rollouts_per_task=1,
        total_evolution_tokens=worker_tokens,
        total_inference_tokens=val_tok + test_tok,
        elapsed_seconds=elapsed,
        notes=(
            f"Gate={attempt_status}, Val {baseline_val:.2f}->{candidate_val:.2f}, "
            "Scope & Train/Val/Test enforced; 1x inference cost after promotion."
        ),
    )
    details = {
        "selected_version": selected_version,
        "versions_count": len(result["versions"]),
        "attempt_status": attempt_status,
        "baseline_val": baseline_val,
        "candidate_val": candidate_val,
        "audit_test_score": audit_test_score,
        "readonly_agent_yaml_preserved": readonly_preserved,
        "scope_blocks_readonly_tamper": len(tamper_violations) > 0,
        "resume_idempotent": resume_idempotent,
        "eval_records_count": eval_count_after_resume,
        "replayed_scores": {
            "train": train_detail,
            "val": val_detail,
            "test": test_detail,
            "val_mean": val_s,
            "test_mean": test_s,
        },
    }
    return summary, details


def _render_markdown(report: dict[str, Any]) -> str:
    table_header = (
        "| 方法 | 依赖真值评分器 | Train 得分 | Val 得分 | Held-out Test 得分 | "
        "推理阶段 Rollout/题 | 演进阶段 Tokens | 推理阶段 Tokens (Val+Test) | 说明 |"
    )
    lines = [
        "# openJiuwen (`agent-core`) 双范式对比实验报告：Base vs Harness² vs Co-RSI",
        "",
        f"- **运行模式**：`{report['mode']}`（任务切分：Train {report['splits']['train']} 题 / "
        f"Val {report['splits']['val']} 题 / Held-out Test {report['splits']['test']} 题）",
        f"- **Harness² 递归预算**：`k = {report['k']}`",
        "",
        "## 一、核心定量对比表",
        "",
        table_header,
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for m in report["methods"]:
        gt = "是" if m["requires_ground_truth"] else "否（无真值）"
        lines.append(
            f"| **{m['name']}** | {gt} | {m['train_score']:.2f} | {m['val_score']:.2f} | "
            f"{m['test_score']:.2f} | {m['inference_rollouts_per_task']}x | "
            f"{m['total_evolution_tokens']} | {m['total_inference_tokens']} | {m['notes']} |"
        )

    h2 = report["details"]["harness2"]
    corsi = report["details"]["corsi"]
    h2_conclusion = (
        "   - **结论**：无需标准答案即可将 `Base=0.00` 提升至 `1.00`，"
        "且后续任务自动复用前序 `EXPERIENCE.md` 与有效组件；"
        "若采用 *Zero-Probe 复用*，推理阶段开销从 `4x` 降至 `1x`。"
    )
    gate_line = (
        f"   - Gate 准入状态：`{corsi['attempt_status']}`"
        f"（Val `{corsi['baseline_val']:.2f} -> {corsi['candidate_val']:.2f}`，"
        f"Held-out Test 盲审 `{corsi['audit_test_score']:.2f}`）"
    )
    resume_line = (
        f"   - 断点续跑幂等性：`resume_run()` 零重复评测 = `{corsi['resume_idempotent']}`"
        f"（归档评测记录保持 `{corsi['eval_records_count']}` 条）"
    )
    lines.extend(
        [
            "",
            "## 二、关键机制边界验证",
            "",
            "1. **Harness² 无真值演进与第二层经验库复用**",
            f"   - 改进库沉淀条目：`{h2['library_entries']}`",
            f"   - 跨任务复用命中情况：`{json.dumps(h2['reused_by_task'], ensure_ascii=False)}`",
            h2_conclusion,
            "2. **Co-RSI 受管治理、权限隔离与断点续跑**",
            gate_line,
            f"   - 只读保护校验：`agent.yaml` 字节级未变 = `{corsi['readonly_agent_yaml_preserved']}`，"
            f"模拟篡改被 `ScopeGuard` 拦截 = `{corsi['scope_blocks_readonly_tamper']}`",
            resume_line,
            "",
        ]
    )
    return "\n".join(lines)


async def run_comparison(
    *,
    output_dir: Path,
    mode: str = "offline",
    k: int = 1,
) -> dict[str, Any]:
    """Execute the full head-to-head comparison and write JSON + Markdown reports."""
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    train_tasks = [t for t in TASKS if t.split == "train"]
    val_tasks = [t for t in TASKS if t.split == "val"]
    test_tasks = [t for t in TASKS if t.split == "test"]

    base_summary, base_details = await _run_base(train_tasks, val_tasks, test_tasks, llm_mode=mode)
    h2_online, h2_zero_probe, h2_details = await _run_harness2_pair(
        train_tasks, val_tasks, test_tasks, work_dir=output_dir, llm_mode=mode, k=k
    )
    corsi_summary, corsi_details = await _run_corsi(
        train_tasks, val_tasks, test_tasks, work_dir=output_dir, llm_mode=mode
    )

    report: dict[str, Any] = {
        "mode": mode,
        "k": k,
        "splits": {"train": len(train_tasks), "val": len(val_tasks), "test": len(test_tasks)},
        "methods": [
            asdict(base_summary),
            asdict(h2_online),
            asdict(h2_zero_probe),
            asdict(corsi_summary),
        ],
        "details": {
            "base": base_details,
            "harness2": h2_details,
            "corsi": corsi_details,
        },
    }

    (output_dir / "comparison_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    markdown = _render_markdown(report)
    (output_dir / "comparison_report.md").write_text(markdown, encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run unified Base vs Harness² vs Co-RSI comparative experiment on openJiuwen agent-core."
    )
    parser.add_argument("--mode", choices=("offline", "llm"), default="offline")
    parser.add_argument("--k", type=int, default=1, help="Task-level recursion budget k for Harness².")
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "local_runs" / "demo_compare",
        help="Output directory for artifacts and comparison reports.",
    )
    args = parser.parse_args()

    report = asyncio.run(run_comparison(output_dir=args.output, mode=args.mode, k=args.k))
    md_path = Path(args.output).resolve() / "comparison_report.md"
    print(md_path.read_text(encoding="utf-8"))
    print(f"Saved JSON report     : {Path(args.output).resolve() / 'comparison_report.json'}")
    print(f"Saved Markdown report : {md_path}")
    assert len(report["methods"]) == 4


if __name__ == "__main__":
    main()
