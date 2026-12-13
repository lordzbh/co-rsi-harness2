"""Harness² Task-Level + Harnessing-Level recursive orchestration engine."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from demo.common.agent import ReconciliationAgent
from demo.harness2_approach.editor import (
    compare_behavior,
    compose_harness,
    propose_candidates,
)
from demo.harness2_approach.library_store import ImprovementLibrary, LibraryEntry


@dataclass
class TaskRecursionReport:
    task_id: str
    reference_result: dict[str, Any]
    final_result: dict[str, Any]
    adopted_harness_dir: Path
    edited_files: list[str]
    contrast_evidence: list[str]
    reused_entries: list[str]
    total_rollouts: int
    total_tokens: int
    library_entry: LibraryEntry | None


def _deliverable_quality_proxy(result: dict[str, Any]) -> tuple[int, int, int]:
    """Anonymized ground-truth-free selection proxy used when k > 1."""
    deliv = result["deliverable"]
    trace = result["trace"]
    return (
        int(bool(deliv.get("verified_by_script"))),
        len(deliv.get("discrepancies", {})),
        len(trace.get("loaded_sources", [])),
    )


class Harness2Engine:
    """Runs Harness² two-level recursion over an open-world stream of tasks.

    - Level 1 (Task-level recursion): Reference -> Propose (Invariant + Domain) -> Probe -> Compose.
      Supports `k >= 1` in `parallel` or `sequential` mode. Uses ZERO ground-truth labels.
    - Level 2 (Harnessing-level recursion): Reflects on observed contrasts and updates
      `ImprovementLibrary` (adopted harness + EXPERIENCE.md) for subsequent tasks.
    """

    def __init__(
        self,
        *,
        base_harness_dir: Path,
        work_root: Path,
        llm_mode: str = "offline",
    ) -> None:
        self.base_harness_dir = Path(base_harness_dir).resolve()
        self.work_root = Path(work_root).resolve()
        self.work_root.mkdir(parents=True, exist_ok=True)
        self.llm_mode = llm_mode
        self.library = ImprovementLibrary(self.work_root / "improvement_library")

    async def _run_agent(self, harness_dir: Path, public_task: dict[str, Any]) -> dict[str, Any]:
        agent = ReconciliationAgent().configure(
            {"harness_dir": str(harness_dir), "llm_mode": self.llm_mode}
        )
        return await agent.invoke(public_task)

    async def _contrastive_step(
        self,
        *,
        public_task: dict[str, Any],
        current_harness: Path,
        step_dir: Path,
        library_entries: list[LibraryEntry],
        variant_index: int = 0,
    ) -> dict[str, Any]:
        """Single Propose -> Probe -> Compose step Phi(q_t, H, E; R_t)."""
        ref_result = await self._run_agent(current_harness, public_task)
        inv_prop, dom_prop = propose_candidates(
            base_harness_dir=current_harness,
            reference_result=ref_result,
            work_dir=step_dir,
            library_entries=library_entries,
            variant_index=variant_index,
        )

        inv_result = await self._run_agent(inv_prop.harness_dir, public_task)
        dom_result = await self._run_agent(dom_prop.harness_dir, public_task)

        inv_contrast = compare_behavior("invariant", ref_result, inv_result)
        dom_contrast = compare_behavior("domain", ref_result, dom_result)

        composed_dir, edited_files, evidence = compose_harness(
            base_harness_dir=current_harness,
            candidates=[(inv_prop, inv_contrast), (dom_prop, dom_contrast)],
            output_dir=step_dir / f"composed_{variant_index}",
        )
        composed_result = await self._run_agent(composed_dir, public_task)

        tokens = sum(
            r["usage"]["total_tokens"] for r in (ref_result, inv_result, dom_result, composed_result)
        )
        reused = [
            entry_id
            for entry_id in (inv_prop.reused_from_library, dom_prop.reused_from_library)
            if entry_id is not None
        ]
        return {
            "reference": ref_result,
            "composed_dir": composed_dir,
            "composed_result": composed_result,
            "edited_files": edited_files,
            "evidence": evidence,
            "reused": sorted(set(reused)),
            "rollouts": 4,
            "tokens": tokens,
        }

    async def run_task(
        self,
        public_task: dict[str, Any],
        *,
        k: int = 1,
        recursion_mode: str = "parallel",
        domain: str = "budget_reconciliation",
    ) -> TaskRecursionReport:
        """Refine the harness for `public_task` starting from clean H_0, then update R_t."""
        task_id = str(public_task["task_id"])
        task_dir = self.work_root / "tasks" / task_id
        task_dir.mkdir(parents=True, exist_ok=True)
        library_entries = self.library.retrieve_relevant(domain=domain)

        total_rollouts = 0
        total_tokens = 0
        reused_all: set[str] = set()

        if recursion_mode == "sequential":
            current_harness = self.base_harness_dir
            first_reference: dict[str, Any] | None = None
            last_step: dict[str, Any] | None = None
            all_evidence: list[str] = []
            all_edited: set[str] = set()
            for r in range(max(1, k)):
                step = await self._contrastive_step(
                    public_task=public_task,
                    current_harness=current_harness,
                    step_dir=task_dir / f"seq_step_{r}",
                    library_entries=library_entries,
                    variant_index=r,
                )
                if first_reference is None:
                    first_reference = step["reference"]
                current_harness = step["composed_dir"]
                last_step = step
                total_rollouts += step["rollouts"]
                total_tokens += step["tokens"]
                reused_all.update(step["reused"])
                all_evidence.extend(step["evidence"])
                all_edited.update(step["edited_files"])

            assert first_reference is not None and last_step is not None
            adopted_dir = last_step["composed_dir"]
            final_result = last_step["composed_result"]
            edited_files = sorted(all_edited)
            contrast_evidence = all_evidence
        else:
            # Parallel recursion: run k independent contrastive branches and select anonymized best.
            branches: list[dict[str, Any]] = []
            for j in range(max(1, k)):
                step = await self._contrastive_step(
                    public_task=public_task,
                    current_harness=self.base_harness_dir,
                    step_dir=task_dir / f"par_branch_{j}",
                    library_entries=library_entries,
                    variant_index=j,
                )
                branches.append(step)
                total_rollouts += step["rollouts"]
                total_tokens += step["tokens"]
                reused_all.update(step["reused"])

            best = max(branches, key=lambda b: _deliverable_quality_proxy(b["composed_result"]))
            first_reference = best["reference"]
            adopted_dir = best["composed_dir"]
            final_result = best["composed_result"]
            edited_files = best["edited_files"]
            contrast_evidence = best["evidence"]

        # Level 2: Harnessing-level recursion — reflect and persist evidence-backed entry into R_{t+1}.
        library_entry = self.library.record_entry(
            task_id=task_id,
            domain=domain,
            adopted_harness_dir=adopted_dir,
            edited_files=edited_files,
            evidence_lines=contrast_evidence,
            summary=(
                "Combined invariant process guardrails (source inventory + verify.py) "
                "with domain cross-source reconciliation skill."
            ),
        )

        return TaskRecursionReport(
            task_id=task_id,
            reference_result=first_reference,
            final_result=final_result,
            adopted_harness_dir=adopted_dir,
            edited_files=edited_files,
            contrast_evidence=contrast_evidence,
            reused_entries=sorted(reused_all),
            total_rollouts=total_rollouts,
            total_tokens=total_tokens,
            library_entry=library_entry,
        )
