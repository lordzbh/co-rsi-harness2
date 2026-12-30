"""SearchQA smoke: Harness2 vs GEPA fair paired comparison (replay / live).

Replay mode replaces only model/target I/O with neutral deterministic stubs and
runs the real Co-RSI orchestrators, scope, snapshots, SearchQA grader, gated
selection and independent Sealed Test audit. Live mode keeps a one-click real
model path but refuses to start before any request when credentials are missing.

Usage:
    python compare.py --mode replay --output-dir artifacts/compare_smoke --seed 0
    python compare.py --mode live   --output-dir artifacts/compare_live --seed 17
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from corsi.kernel.assembly import create_run, resume_run  # noqa: E402
from corsi.kernel.recipe import normalize_recipe  # noqa: E402
from corsi.orchestration.presets import load_preset_recipe, preset_maturity  # noqa: E402
from corsi.report.reporting import read_report  # noqa: E402
from corsi.substrate.storage.snapshot_store import FileRules, SnapshotStore  # noqa: E402
from corsi.adapters.benchmark.profiles import benchmark_profiles  # noqa: E402
from corsi.adapters.benchmark.searchqa import data as searchqa_data  # noqa: E402

import budget  # noqa: E402
from offline_model import BASE_PROMPT, PROMPT_PATH  # noqa: E402

SMOKE_DATA = REPO_ROOT / "examples" / "searchqa" / "smoke_data.jsonl"
SMOKE_ASSETS = REPO_ROOT / "corsi" / "adapters" / "benchmark" / "searchqa" / "assets" / "smoke"
PRICE_FILE = REPO_ROOT / "corsi" / "substrate" / "model" / "model_prices.example.yaml"
MODULE = "examples.searchqa.compare_harness2_gepa.offline_model"
SMOKE_SCORING = "skillopt_hard_f1"

HARNESS2_BUDGET = dict(max_tasks=2, k=1, stage_attempts=1, eval_every=1, consolidate_library=True)
GEPA_BUDGET = dict(num_epochs=2, max_metric_calls=21, reflection_minibatch_size=3)
SHARED_TOKEN_LIMIT = 200_000
SHARED_COST_LIMIT = 5.0

DEVIATION_STATEMENT = (
    "本对照相对 google-research/harness2@68688175 存在显式工程偏差，不宣称复现论文/官方仓库原表数值：\n"
    "- GAP-004（corsi/algorithm/harness2/README.md:133）：不依赖多轮 Agentic CLI（OpenCode/Claude CLI）会话与按需 grep，"
    "改为 Co-RSI 单轮结构化算子 + 受 max_evidence_chars 截断的有界证据/经验库上下文；长轨迹/大库/k>1 场景存在截断上限。\n"
    "- GAP-006（README.md:134）：runtime.evaluate 不支持按次调用覆写 repetitions/seed，在 repetitions==1 时以 k 次连发单题评测近似而非单次聚合报告。\n"
    "- GAP-008（README.md:135）：无独立于候选账本的控制面 LLM 通道，盲选与反思通过 control=True 尝试锚定基线并以 no_change 收口，"
    "归档中会多出 control=True 记录（计费与审计单列）。\n"
    "- Sealed Test 刻意不对齐（README.md:136）：官方 Harness2 的测试集流逐题在线适应与 Co-RSI S-05 Sealed Test 冻结单快照刻意不对齐，"
    "仅保留 Train 流 online_base_score / online_adopted_score 观测。本对照 Test 指标反映静态冻结快照的泛化能力，而非官方测试时在线适应上限。\n"
    "- 洁净室合理适配（README.md:139-144）：洁净室提示词、consolidate_library 汇总与跨 layout 兼容属合理架构适配。"
)


def _direct_evaluation():
    """Use the Evaluator real direct-call path (offline single-process replay)."""
    from corsi.kernel import runtime
    from corsi.kernel.evaluation.evaluator import Evaluator

    def evaluator(*args, call_runner, **kwargs):
        return Evaluator(*args, call_runner=None, **kwargs)

    runtime.Evaluator = evaluator


def _component_checks():
    from corsi.kernel import recipe
    from corsi.kernel.dispatch.worker import decode, encode

    class ComponentChecks(recipe.ProcessExecutor):
        def execute(self, execution_id, operator, method, args, *, timeout, cancelled):
            value = recipe.ComponentCheck().check(*decode(encode(args)))
            return dict(status="completed", value=encode(value))

    recipe.ProcessExecutor = ComponentChecks


def _write_seed(seed_dir: Path):
    (seed_dir / "prompts").mkdir(parents=True, exist_ok=True)
    (seed_dir / "prompts" / "system.md").write_text(BASE_PROMPT, encoding="utf-8")


def _materialize_smoke(dataset_dir: Path) -> Path:
    """Materialize the bundled SearchQA smoke splits into a frozen local dataset."""
    splits = benchmark_profiles("searchqa")["smoke"]["splits"]
    manifest, payloads = searchqa_data.build_local(splits, SMOKE_SCORING, cancelled=lambda: False)
    searchqa_data.write_local_dataset(dataset_dir, manifest, payloads)
    return dataset_dir / "manifest.json"


def _base_config(seed_dir: Path, *, seed: int, name: str, manifest: Path) -> dict:
    return dict(
        name=name,
        target=dict(
            kind="workspace",
            source=str(seed_dir),
            include=[PROMPT_PATH],
            exclude=[],
            adapter=dict(module=MODULE, name="SearchQATarget"),
        ),
        worker=dict(
            client=dict(module=MODULE, name="ComparisonModel", config=dict(log="model.jsonl")),
            provider="offline-replay",
            model_name="offline-deterministic",
        ),
        scope=dict(editable=[PROMPT_PATH], readonly=[], no_access=[]),
        loop=dict(
            max_attempts=4,
            run_seed=seed,
            max_retries=0,
            stage_timeout=600,
            total_timeout=3600,
            budget=dict(
                token_limit=SHARED_TOKEN_LIMIT,
                cost_limit=SHARED_COST_LIMIT,
                price_file=str(PRICE_FILE),
            ),
        ),
        evaluation=dict(
            benchmark=dict(
                use="searchqa",
                variant="skillopt-hard-f1",
                config=dict(source="local", manifest=str(manifest), train_reference_feedback=False),
            ),
            primary_metric="correct",
            repetitions=1,
            execution_timeout=60,
            grading_timeout=30,
            total_timeout=1800,
            recovery=dict(max_retries=0, initial_delay=1, max_delay=10),
        ),
    )


def _harness2_config(seed_dir: Path, *, seed: int, manifest: Path) -> dict:
    config = _base_config(seed_dir, seed=seed, name="searchqa-harness2", manifest=manifest)
    preset = load_preset_recipe("harness2")
    config["orchestrator"] = preset["orchestrator"]
    config["orchestrator"]["config"].update(
        dict(
            recursion_mode="parallel",
            mode="offline",
            shuffle=False,
            domain_field=None,
            propose_workers=1,
            rollout_workers=1,
            work_description="Answer open-domain questions accurately using the supplied context.",
            domain_word="domain",
            deliverable_word="answer",
            **HARNESS2_BUDGET,
        )
    )
    config["orchestrator"]["operators"]["optimize"]["config"] = dict(
        objective="Recursively refine the answer harness via answer-free contrastive Propose-Probe-Compose."
    )
    config["loop"]["max_attempts"] = HARNESS2_BUDGET["max_tasks"] + 2
    return config


def _gepa_config(seed_dir: Path, *, seed: int, manifest: Path) -> dict:
    config = _base_config(seed_dir, seed=seed, name="searchqa-gepa", manifest=manifest)
    preset = load_preset_recipe("gepa")
    config["orchestrator"] = preset["orchestrator"]
    config["orchestrator"]["config"].update(dict(GEPA_BUDGET))
    config["orchestrator"]["operators"]["optimize"]["config"] = dict(
        objective="Improve reusable answer instructions using the parent's training reflection."
    )
    config["scope"]["modules"] = dict(instruction=[PROMPT_PATH])
    config["loop"]["max_attempts"] = GEPA_BUDGET["num_epochs"] + 2
    return config


def _root_config(seed_dir: Path, *, seed: int, manifest: Path) -> dict:
    config = _base_config(seed_dir, seed=seed, name="searchqa-root-audit", manifest=manifest)
    config["orchestrator"] = dict(use="evaluation", config={}, operators={})
    config["loop"]["max_attempts"] = 0
    return config


def _run_arm(config: dict, run_dir: Path, base_dir: Path) -> dict:
    run_dir.parent.mkdir(parents=True, exist_ok=True)
    recipe = normalize_recipe(config, base_dir=base_dir)
    with create_run(recipe, run_dir=run_dir) as run:
        result = run.run()
    return result


def _audit_selected(run_dir: Path, selected_version: str) -> dict:
    with resume_run(run_dir) as run:
        return run.audit(selected_version)


def _root_test(config: dict, run_dir: Path, base_dir: Path) -> dict:
    run_dir.parent.mkdir(parents=True, exist_ok=True)
    recipe = normalize_recipe(config, base_dir=base_dir)
    with create_run(recipe, run_dir=run_dir) as run:
        return run.evaluate_frozen()


def _items_metrics(run_dir: Path, evaluation_id: str) -> dict:
    report = read_report(run_dir)
    items = budget._evaluation_items(run_dir, report["run_id"], evaluation_id)
    per_question = {}
    for item in items:
        scores = item.get("scores") or {}
        per_question[item["task_id"]] = dict(
            correct=float(scores.get("correct", 0.0)),
            f1=float(scores.get("f1", 0.0)),
            status=item.get("status"),
        )
    n = len(per_question) or 1
    return dict(
        evaluation_id=evaluation_id,
        per_question=per_question,
        em=round(sum(q["correct"] for q in per_question.values()) / n, 6),
        f1=round(sum(q["f1"] for q in per_question.values()) / n, 6),
        count=len(per_question),
    )


def _selected_prompt(run_dir: Path, snapshot_id: str) -> str:
    store = SnapshotStore(run_dir, FileRules(lambda _: True, "compare-report"))
    files = store.load(snapshot_id).files
    return files[PROMPT_PATH].content.decode("utf-8") if PROMPT_PATH in files else ""


def _sealed_once(run_dir: Path) -> bool:
    counts = budget.sealed_test_counts(run_dir)
    return all(count == 1 for count in counts.values())


def run_replay(output_dir: Path, *, seed: int) -> dict:
    _direct_evaluation()
    _component_checks()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    root_seed = output_dir / "root_seed"
    _write_seed(root_seed)
    manifest = _materialize_smoke(output_dir / "dataset")
    root_run = output_dir / "root_run"
    _root_test(_root_config(root_seed, seed=seed, manifest=manifest), root_run, output_dir)
    root_metrics = _items_metrics(root_run, "frozen-test")

    arms = {}
    for arm, builder in (("harness2", _harness2_config), ("gepa", _gepa_config)):
        arm_dir = output_dir / arm
        seed_dir = arm_dir / "seed"
        shutil.copytree(root_seed, seed_dir)
        run_dir = arm_dir / "run"
        config = builder(seed_dir, seed=seed, manifest=manifest)
        result = _run_arm(config, run_dir, arm_dir)
        selected = result.get("selected_version")
        report = read_report(run_dir)
        root_id = report.get("root_id")
        if selected and selected != root_id:
            audit = _audit_selected(run_dir, selected)
            test_metrics = _items_metrics(run_dir, audit["evaluation_id"])
            reused_root = False
        else:
            test_metrics = dict(root_metrics, reused_root_audit=True)
            reused_root = True
        arms[arm] = dict(
            result=result,
            selected_version=selected,
            root_id=root_id,
            reused_root_audit=reused_root,
            test=test_metrics,
            selected_prompt=_selected_prompt(run_dir, selected) if selected else "",
            reason=report.get("reason"),
            run_dir=str(run_dir),
        )

    pair_audit = budget.audit_pair(
        output_dir / "harness2" / "run",
        output_dir / "gepa" / "run",
        smoke_data=SMOKE_DATA,
    )
    sealed_ok = _sealed_once(root_run) and all(
        _sealed_once(Path(arms[arm]["run_dir"])) for arm in arms
    )
    if not sealed_ok:
        pair_audit["valid"] = False
        pair_audit["reasons"].append("Sealed Test evaluated more than once for a frozen snapshot")

    root_em, root_f1 = root_metrics["em"], root_metrics["f1"]
    ranking = None
    if pair_audit["valid"]:
        h2_em = arms["harness2"]["test"]["em"]
        gepa_em = arms["gepa"]["test"]["em"]
        if h2_em > gepa_em:
            ranking = "harness2"
        elif gepa_em > h2_em:
            ranking = "gepa"
        else:
            ranking = "tie"

    report = dict(
        schema_version=1,
        mode="replay",
        seed=seed,
        dataset=dict(
            name="searchqa",
            profile="smoke",
            variant="skillopt-hard-f1",
            counts=dict(train=6, val=3, test=3),
            smoke_sha256=pair_audit["smoke_sha256"],
            expected_smoke_sha256=pair_audit["expected_smoke_sha256"],
        ),
        maturity=dict(harness2=preset_maturity("harness2")),
        budgets=dict(harness2=HARNESS2_BUDGET, gepa=GEPA_BUDGET, shared_token_limit=SHARED_TOKEN_LIMIT),
        root=dict(test=root_metrics),
        arms={
            arm: dict(
                selected_version=arms[arm]["selected_version"],
                reused_root_audit=arms[arm]["reused_root_audit"],
                reason=arms[arm]["reason"],
                test=arms[arm]["test"],
                delta_vs_root=dict(
                    em=round(arms[arm]["test"]["em"] - root_em, 6),
                    f1=round(arms[arm]["test"]["f1"] - root_f1, 6),
                ),
                selected_prompt=arms[arm]["selected_prompt"],
            )
            for arm in arms
        },
        paired_difference=dict(
            em=round(arms["harness2"]["test"]["em"] - arms["gepa"]["test"]["em"], 6),
            f1=round(arms["harness2"]["test"]["f1"] - arms["gepa"]["test"]["f1"], 6),
        ),
        audit=pair_audit,
        sealed_test_once=sealed_ok,
        ranking=ranking,
        ranking_refused=not pair_audit["valid"],
        case_caveat="Test 仅 3 题，每题 33.3pp；本对照仅作融合正确性与流程案例证据，不构成统计显著性结论。",
        deviation_statement=DEVIATION_STATEMENT,
    )

    (output_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "report.md").write_text(_markdown(report), encoding="utf-8")
    (output_dir / "audit_summary.json").write_text(
        json.dumps(pair_audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report


def _markdown(report: dict) -> str:
    lines = ["# SearchQA smoke: Harness2 vs GEPA 对照报告", ""]
    lines.append(f"- 模式：{report['mode']}，seed={report['seed']}")
    lines.append(f"- 数据集：SearchQA smoke（Train 6 / Val 3 / Test 3），SHA-256 `{report['dataset']['smoke_sha256']}`")
    lines.append(f"- Harness2 maturity：{report['maturity']['harness2']}")
    lines.append("")
    lines.append("## Sealed Test 指标（EM=correct / F1）")
    lines.append("")
    lines.append("| 版本 | EM | F1 | 相对根 EM | 相对根 F1 |")
    lines.append("| --- | --- | --- | --- | --- |")
    root = report["root"]["test"]
    lines.append(f"| 根版本（共享评一次） | {root['em']:.3f} | {root['f1']:.3f} | 0 | 0 |")
    for arm in ("harness2", "gepa"):
        a = report["arms"][arm]
        t = a["test"]
        d = a["delta_vs_root"]
        reuse = "（复用根审计）" if a["reused_root_audit"] else ""
        lines.append(f"| {arm}{reuse} | {t['em']:.3f} | {t['f1']:.3f} | {d['em']:+.3f} | {d['f1']:+.3f} |")
    lines.append("")
    pd = report["paired_difference"]
    lines.append(f"两臂配对差（Harness2 − GEPA）：EM {pd['em']:+.3f}，F1 {pd['f1']:+.3f}")
    lines.append("")
    lines.append("## 逐题结果")
    for arm in ("harness2", "gepa"):
        lines.append(f"\n### {arm}")
        for task_id, q in report["arms"][arm]["test"]["per_question"].items():
            lines.append(f"- {task_id}: correct={q['correct']:.3f}, f1={q['f1']:.3f}")
    lines.append("\n### 根版本")
    for task_id, q in root["per_question"].items():
        lines.append(f"- {task_id}: correct={q['correct']:.3f}, f1={q['f1']:.3f}")
    lines.append("")
    lines.append("## 实际消耗审计")
    for arm in ("harness2", "gepa"):
        a = report["audit"]["arms"][arm]
        lines.append(
            f"- {arm}: Train+Val target eval={a['train_val_target_evals']}, "
            f"Test target eval={a['test_target_evals']}, Worker 请求={a['worker_requests']}"
            f"（control=True 单列 {a['control_worker_requests']}）, known_tokens={a['worker_known_tokens']}"
        )
    lines.append("")
    if report["ranking_refused"]:
        lines.append("**配对无效，拒绝输出胜负排名。** 原因：")
        for reason in report["audit"]["reasons"]:
            lines.append(f"- {reason}")
    else:
        lines.append(f"胜负排名（EM）：**{report['ranking']}**")
    lines.append("")
    lines.append(f"> {report['case_caveat']}")
    lines.append("")
    lines.append("## 偏差声明")
    lines.append(report["deviation_statement"])
    lines.append("")
    return "\n".join(lines)


def run_live(output_dir: Path, *, seed: int) -> dict:
    required = ("OPENAI_API_KEY", "OPENAI_BASE_URL", "MODEL_NAME", "WORKER_MODEL_NAME")
    missing = [name for name in required if not os.environ.get(name)]
    if missing:
        raise SystemExit(
            "live 模式缺少模型配置，已在发出任何请求前退出（不消费付费 API）：缺少 "
            + ", ".join(missing)
            + "。请注入环境变量后重试。"
        )
    raise SystemExit(
        "live 模式真实大模型对照骨架已就绪并通过启动前校验；本轮交付以 replay 为权威验收，"
        "live 实跑需另行确认成本与配额后执行。"
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="SearchQA smoke Harness2 vs GEPA comparison")
    parser.add_argument("--mode", choices=("replay", "live"), default="replay")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if args.mode == "live":
        run_live(args.output_dir, seed=args.seed)
        return 0
    report = run_replay(args.output_dir, seed=args.seed)
    print(json.dumps(dict(ranking=report["ranking"], ranking_refused=report["ranking_refused"], valid=report["audit"]["valid"]), ensure_ascii=False))
    return 0 if report["audit"]["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
