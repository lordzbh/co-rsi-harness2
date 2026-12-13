"""Dual-track scoped editor (Invariant vs Domain), behavioral contrast analyzer, and Composer.

Implements Harness² §2.2 without any access to ground-truth answers:
- Propose: drafts two scoped candidates from reference trace + ImprovementLibrary.
- Probe contrast: compares observable execution behaviors against the reference run.
- Compose: merges only edits backed by concrete behavioral contrast evidence.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from demo.harness2_approach.library_store import LibraryEntry

INVARIANT_GUARDRAIL_POLICY = """# Process-level guardrails enforced by GuardrailAuditRail (AgentRail).
inventory_all_sources: true
require_reopen_verify: true
require_structured_sections: true
"""

INVARIANT_TOOL_GUIDANCE = """# Tool Usage Guidance

1. Always inventory and call `read_source` on ALL available source files before drafting.
2. Never finalize a budget memo before `GuardrailAuditRail` executes `scripts/verify.py`.
"""

INVARIANT_VERIFY_SCRIPT = '''"""Post-write verification script executed by GuardrailAuditRail when enabled."""

from __future__ import annotations


def verify_deliverable(deliverable: dict, loaded_sources: dict) -> dict:
    """Verify source coverage, required executive memo sections, and numeric fields."""
    memo = str(deliverable.get("memo", ""))
    issues: list[str] = []
    if len(loaded_sources) < 2:
        issues.append("fewer than 2 sources were inventoried")
    for header in ("## Summary", "## Discrepancy Log", "## Action Items"):
        if header not in memo:
            issues.append(f"missing section: {header}")
    if deliverable.get("reconciled_total") is None:
        issues.append("reconciled_total is missing")
    return {"passed": not issues, "issues": issues}
'''

DOMAIN_RECONCILE_SKILL = """---
name: reconcile
description: Cross-source budget, schedule, and vendor rebate reconciliation procedure.
---

# Reconcile Skill (Cross-Source Procedure)

1. Start from `budget_sheet` line items and its `reported_total`.
2. Recompute true `labor` from `schedule_log`: `labor_hours * hourly_rate`, recording the delta.
3. Apply every signed fee, surcharge, discount, credit, rebate, or waiver in `schedule_log`
   and `vendor_email` to the matching budget category prefix.
4. Compute `reconciled_total = sum(adjusted_items)` and `variance = reconciled_total - reported_total`.
5. Log every non-zero discrepancy by category under `## Discrepancy Log` and summarize in `## Summary`.
"""

DOMAIN_MEMORY_NOTES = """# Working Memory Notes

- Cross-source reconciliation requires matching `schedule_log` (hours * hourly_rate + surcharges)
  and `vendor_email` (discounts/rebates/waivers) against `budget_sheet` line items.
- Always document signed deltas so leadership can trace every variance to a concrete source.
"""


@dataclass(frozen=True)
class CandidateProposal:
    track: str  # "invariant" or "domain"
    harness_dir: Path
    edited_files: tuple[str, ...]
    rationale: str
    reused_from_library: str | None = None


@dataclass(frozen=True)
class BehavioralContrast:
    track: str
    sources_delta: int
    discrepancies_delta: int
    verification_gained: bool
    sections_delta: int
    evidence: tuple[str, ...]

    @property
    def has_positive_evidence(self) -> bool:
        return bool(self.evidence)


def _count_sections(memo: str) -> int:
    return sum(1 for h in ("## Summary", "## Discrepancy Log", "## Action Items") if h in memo)


def _copy_base(base_dir: Path, dst_dir: Path) -> Path:
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    shutil.copytree(base_dir, dst_dir)
    return dst_dir


def propose_candidates(
    *,
    base_harness_dir: Path,
    reference_result: dict[str, Any],
    work_dir: Path,
    library_entries: list[LibraryEntry],
    variant_index: int = 0,
) -> tuple[CandidateProposal, CandidateProposal]:
    """Propose two scoped candidates (Invariant + Domain) using ONLY reference trace & library."""
    trace = reference_result["trace"]
    deliverable = reference_result["deliverable"]
    missing_sources = len(trace["loaded_sources"]) < len(trace["available_sources"])
    unverified = not bool(deliverable.get("verified_by_script", False))
    no_discrepancies = len(deliverable.get("discrepancies", {})) == 0

    latest_lib = library_entries[-1] if library_entries else None

    # --- Track 1: Invariant candidate (process guardrails, tool guidance, verification script) ---
    inv_dir = _copy_base(base_harness_dir, work_dir / f"candidate_invariant_{variant_index}")
    inv_edited: list[str] = []
    reused_inv: str | None = None

    if latest_lib is not None and "guardrails/policy.yaml" in latest_lib.edited_files:
        for rel in ("guardrails/policy.yaml", "tools/guidance.md", "scripts/verify.py"):
            src = latest_lib.harness_dir / rel
            if src.is_file():
                (inv_dir / rel).write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
                inv_edited.append(rel)
        reused_inv = latest_lib.entry_id
        inv_rationale = (
            f"Reused proven invariant guardrails & verification script from {latest_lib.entry_id}."
        )
    else:
        if missing_sources or unverified:
            (inv_dir / "guardrails" / "policy.yaml").write_text(INVARIANT_GUARDRAIL_POLICY, encoding="utf-8")
            (inv_dir / "tools" / "guidance.md").write_text(INVARIANT_TOOL_GUIDANCE, encoding="utf-8")
            (inv_dir / "scripts" / "verify.py").write_text(INVARIANT_VERIFY_SCRIPT, encoding="utf-8")
            inv_edited = ["guardrails/policy.yaml", "tools/guidance.md", "scripts/verify.py"]
        inv_rationale = (
            "Observed skipped input sources and unverified submission in reference trace; "
            "enabled GuardrailAuditRail inventory + reopen verification script."
        )

    invariant = CandidateProposal(
        track="invariant",
        harness_dir=inv_dir,
        edited_files=tuple(inv_edited),
        rationale=inv_rationale,
        reused_from_library=reused_inv,
    )

    # --- Track 2: Domain candidate (cross-source reconciliation skill & domain memory) ---
    dom_dir = _copy_base(base_harness_dir, work_dir / f"candidate_domain_{variant_index}")
    dom_edited: list[str] = []
    reused_dom: str | None = None

    if latest_lib is not None and "skills/reconcile/SKILL.md" in latest_lib.edited_files:
        for rel in ("skills/reconcile/SKILL.md", "memory/notes.md", "tools/guidance.md"):
            src = latest_lib.harness_dir / rel
            if src.is_file():
                (dom_dir / rel).write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
                dom_edited.append(rel)
        reused_dom = latest_lib.entry_id
        dom_rationale = f"Reused proven domain reconciliation skill from {latest_lib.entry_id}."
    else:
        if no_discrepancies or missing_sources:
            (dom_dir / "skills" / "reconcile" / "SKILL.md").write_text(DOMAIN_RECONCILE_SKILL, encoding="utf-8")
            (dom_dir / "memory" / "notes.md").write_text(DOMAIN_MEMORY_NOTES, encoding="utf-8")
            # Domain probe also needs multi-source visibility to observe domain reconciliation effect.
            (dom_dir / "tools" / "guidance.md").write_text(INVARIANT_TOOL_GUIDANCE, encoding="utf-8")
            dom_edited = ["skills/reconcile/SKILL.md", "memory/notes.md", "tools/guidance.md"]
        dom_rationale = (
            "Reference output reported zero cross-source discrepancies across financial documents; "
            "added structured cross-source reconciliation procedure to skills/reconcile/SKILL.md."
        )

    domain = CandidateProposal(
        track="domain",
        harness_dir=dom_dir,
        edited_files=tuple(dom_edited),
        rationale=dom_rationale,
        reused_from_library=reused_dom,
    )
    return invariant, domain


def compare_behavior(
    track: str,
    reference_result: dict[str, Any],
    candidate_result: dict[str, Any],
) -> BehavioralContrast:
    """Compute ground-truth-free behavioral contrasts between candidate and reference."""
    ref_trace, cand_trace = reference_result["trace"], candidate_result["trace"]
    ref_deliv, cand_deliv = reference_result["deliverable"], candidate_result["deliverable"]

    sources_delta = len(cand_trace["loaded_sources"]) - len(ref_trace["loaded_sources"])
    discrepancies_delta = len(cand_deliv.get("discrepancies", {})) - len(ref_deliv.get("discrepancies", {}))
    verification_gained = bool(cand_deliv.get("verified_by_script")) and not bool(
        ref_deliv.get("verified_by_script")
    )
    sections_delta = _count_sections(str(cand_deliv.get("memo", ""))) - _count_sections(
        str(ref_deliv.get("memo", ""))
    )

    evidence: list[str] = []
    if sources_delta > 0:
        evidence.append(
            f"[{track}] inventoried {len(cand_trace['loaded_sources'])}/{len(cand_trace['available_sources'])} "
            f"sources (up from {len(ref_trace['loaded_sources'])})"
        )
    if discrepancies_delta > 0:
        evidence.append(
            f"[{track}] surfaced {len(cand_deliv.get('discrepancies', {}))} concrete cross-source "
            f"discrepancies (reference found {len(ref_deliv.get('discrepancies', {}))})"
        )
    if verification_gained:
        evidence.append(f"[{track}] executed and passed scripts/verify.py post-write check")
    if sections_delta > 0:
        evidence.append(f"[{track}] restored {sections_delta} missing executive memo section(s)")

    return BehavioralContrast(
        track=track,
        sources_delta=sources_delta,
        discrepancies_delta=discrepancies_delta,
        verification_gained=verification_gained,
        sections_delta=sections_delta,
        evidence=tuple(evidence),
    )


def compose_harness(
    *,
    base_harness_dir: Path,
    candidates: list[tuple[CandidateProposal, BehavioralContrast]],
    output_dir: Path,
) -> tuple[Path, list[str], list[str]]:
    """Selectively merge only edits supported by observed behavioral contrasts."""
    composed_dir = _copy_base(base_harness_dir, output_dir)
    merged_files: list[str] = []
    merged_evidence: list[str] = []

    for proposal, contrast in candidates:
        if not contrast.has_positive_evidence:
            continue
        merged_evidence.extend(contrast.evidence)
        for rel in proposal.edited_files:
            src = proposal.harness_dir / rel
            if src.is_file():
                dst = composed_dir / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
                if rel not in merged_files:
                    merged_files.append(rel)

    return composed_dir, sorted(merged_files), merged_evidence
