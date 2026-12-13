"""Runnable CLI entrypoint for the Co-RSI managed evolution demo on openJiuwen."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from corsi.kernel.assembly import create_run, resume_run
from corsi.kernel.recipe import load_recipe
from corsi.substrate.evaluation.evaluation_records import EvaluationRecorder

REPO_ROOT = Path(__file__).resolve().parents[2]
DEMO_DIR = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Co-RSI managed evolution demo on openJiuwen agent-core.")
    parser.add_argument("--mode", choices=("offline", "llm"), default="offline")
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "local_runs" / "demo_corsi",
        help="Run directory for Co-RSI archive, snapshots, and audit reports.",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Remove existing output directory before starting a fresh run.",
    )
    args = parser.parse_args()

    recipe_path = DEMO_DIR / ("recipe.llm.yaml" if args.mode == "llm" else "recipe.yaml")
    output_dir = Path(args.output).resolve()
    if args.clean and output_dir.exists():
        shutil.rmtree(output_dir)

    print(f"=== Co-RSI Managed Evolution Demo (openJiuwen agent-core) | mode={args.mode} ===")
    print(f"Recipe         : {recipe_path}")
    print(f"Run directory  : {output_dir}\n")

    if (output_dir / "archive.jsonl").is_file():
        run_ctx = resume_run(output_dir)
    else:
        recipe = load_recipe(recipe_path)
        run_ctx = create_run(recipe, run_dir=output_dir)

    with run_ctx as managed_run:
        result = managed_run.run()
        selected_version = result["selected_version"]
        archive = managed_run._kernel.archive
        baseline_val = EvaluationRecorder(archive).load("baseline")[-1]["report"]["metrics"]["score"]
        candidate_val_records = EvaluationRecorder(archive).load("attempt-0:candidate-val")
        candidate_val = (
            candidate_val_records[-1]["report"]["metrics"]["score"]
            if candidate_val_records
            else baseline_val
        )

    # Kernel.run() closes its coordinator on completion; run held-out Test audit in a fresh session.
    with resume_run(output_dir) as audit_run:
        audit_report = audit_run.audit(selected_version)

    attempt = result["attempts"][0] if result.get("attempts") else {}
    terminal = attempt.get("terminal", {}).get("event", {})
    test_score = audit_report.get("metrics", {}).get("score")

    print("--- Evolution Outcome ---")
    print(f"  Versions recorded         : {len(result['versions'])}")
    print(f"  Selected version          : {result['selected_version']}")
    print(f"  Attempt 0 Gate decision   : {terminal.get('status')} ({terminal.get('reason', '')})")
    print(f"  Validation score (Base)   : {baseline_val:.2f}")
    print(f"  Validation score (Evolved): {candidate_val:.2f}")
    print(f"  Held-out Test audit score : {test_score:.2f} (split='test', never seen during evolution)")
    print(f"  Worker known tokens       : {result.get('usage', {}).get('known_tokens')}")
    print("\nTip: You can also run this exact Recipe via the official CLI:")
    rel_recipe = recipe_path.relative_to(REPO_ROOT)
    print(f"  uv run corsi run --recipe {rel_recipe} --output local_runs/demo_corsi_cli --audit-final")


if __name__ == "__main__":
    main()
