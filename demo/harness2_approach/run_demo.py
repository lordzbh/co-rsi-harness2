"""Runnable CLI entrypoint for the Google Harness² dual-recursion demo on openJiuwen."""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from demo.common.tasks import TASKS, score_deliverable
from demo.harness2_approach.engine import Harness2Engine

REPO_ROOT = Path(__file__).resolve().parents[2]
SEED_HARNESS = REPO_ROOT / "demo" / "common" / "seed_harness"


async def _run(args: argparse.Namespace) -> None:
    output_dir = Path(args.output).resolve()
    engine = Harness2Engine(
        base_harness_dir=SEED_HARNESS,
        work_root=output_dir,
        llm_mode=args.mode,
    )

    # Stream two open-world tasks sequentially so Task 2 demonstrates Harnessing-level
    # reuse of the ImprovementLibrary (EXPERIENCE.md + components) built on Task 1.
    stream_tasks = TASKS[:2]
    print(f"=== Harness² Demo (openJiuwen agent-core) | mode={args.mode} | k={args.k} ({args.recursion}) ===")
    print(f"Work directory: {output_dir}\n")

    for index, task in enumerate(stream_tasks, start=1):
        print(f"--- Open-World Task {index}: {task.task_id} ({task.project_name}) ---")
        report = await engine.run_task(
            task.public_payload(),
            k=args.k,
            recursion_mode=args.recursion,
        )

        # Post-hoc scoring ONLY for human comparison — Harness² never sees ground truth!
        ref_score, _ = score_deliverable(task, report.reference_result["deliverable"])
        final_score, final_reasons = score_deliverable(task, report.final_result["deliverable"])

        print(f"  Reused from Improvement Library : {report.reused_entries or 'None (cold start)'}")
        print(f"  Edited components               : {report.edited_files}")
        print(f"  Rollouts / Tokens spent         : {report.total_rollouts} rollouts / {report.total_tokens} tokens")
        print("  Behavioral contrast evidence    :")
        for line in report.contrast_evidence:
            print(f"    - {line}")
        if report.library_entry is not None:
            print(f"  Library updated (Level-2 RSI)   : {report.library_entry.experience_path}")
        print(f"  [Post-hoc check, unseen by H²]  : Base={ref_score:.2f} -> Refined={final_score:.2f}")
        if final_reasons:
            print(f"  [Remaining issues]              : {final_reasons}")
        print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Google Harness² demo on openJiuwen agent-core.")
    parser.add_argument("--mode", choices=("offline", "llm"), default="offline")
    parser.add_argument("--k", type=int, default=1, help="Task-level recursion budget k.")
    parser.add_argument("--recursion", choices=("parallel", "sequential"), default="parallel")
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "local_runs" / "demo_harness2",
        help="Output directory for adopted harnesses and improvement library.",
    )
    args = parser.parse_args()
    asyncio.run(_run(args))


if __name__ == "__main__":
    main()
