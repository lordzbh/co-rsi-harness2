"""Shared business tasks for comparing Harness² (open-world) and Co-RSI (benchmark-driven).

Each task simulates a realistic cross-document reconciliation assignment:
multiple project documents contain subtle numeric discrepancies that a naive
agent misses unless its harness enforces full source inventorying, structured
reconciliation skills, and post-draft verification.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ReconciliationTask:
    task_id: str
    split: str
    project_name: str
    request: str
    sources: dict[str, dict]
    # Private ground truth used ONLY by Co-RSI's Benchmark.grade() and optional
    # post-hoc evaluation; Harness² never sees expected_metrics during refinement.
    expected_total: int
    expected_variance: int
    required_discrepancy_keys: tuple[str, ...]

    def public_payload(self) -> dict:
        return {
            "task_id": self.task_id,
            "project_name": self.project_name,
            "request": self.request,
            "sources": self.sources,
        }


TASKS: tuple[ReconciliationTask, ...] = (
    ReconciliationTask(
        task_id="q3-summit",
        split="train",
        project_name="Q3 AI Summit",
        request=(
            "Reconcile the Q3 AI Summit budget across all source files and write an "
            "executive memo with reconciled totals, variance, discrepancy log, and action items."
        ),
        sources={
            "budget_sheet": {
                "venue": 40000,
                "catering": 15000,
                "labor": 20000,
                "reported_total": 75000,
            },
            "schedule_log": {
                "labor_hours": 250,
                "hourly_rate": 100,  # True labor = 25000 (+5000 vs budget_sheet)
                "venue_overtime_fee": 3000,  # True venue = 43000 (+3000)
            },
            "vendor_email": {
                "catering_discount": -2000,  # True catering = 13000 (-2000)
                "note": "Confirmed 2000 catering rebate; venue overtime 3000 applies.",
            },
        },
        expected_total=81000,  # 43000 + 13000 + 25000
        expected_variance=6000,  # 81000 - 75000
        required_discrepancy_keys=("labor", "venue", "catering"),
    ),
    ReconciliationTask(
        task_id="cloud-migration",
        split="train",
        project_name="Cloud Migration Wave 2",
        request=(
            "Reconcile the Cloud Migration Wave 2 cost forecast across all source files "
            "and write an executive memo with reconciled totals, variance, discrepancy log, and action items."
        ),
        sources={
            "budget_sheet": {
                "compute": 60000,
                "storage": 12000,
                "labor": 30000,
                "reported_total": 102000,
            },
            "schedule_log": {
                "labor_hours": 320,
                "hourly_rate": 125,  # True labor = 40000 (+10000)
                "compute_burst_fee": 4000,  # True compute = 64000 (+4000)
            },
            "vendor_email": {
                "storage_credit": -3000,  # True storage = 9000 (-3000)
                "note": "Storage credit 3000 approved; burst compute adds 4000.",
            },
        },
        expected_total=113000,  # 64000 + 9000 + 40000
        expected_variance=11000,  # 113000 - 102000
        required_discrepancy_keys=("labor", "compute", "storage"),
    ),
    ReconciliationTask(
        task_id="campus-lab",
        split="val",
        project_name="Campus Robotics Lab Upgrade",
        request=(
            "Reconcile the Campus Robotics Lab Upgrade budget across all source files "
            "and write an executive memo with reconciled totals, variance, discrepancy log, and action items."
        ),
        sources={
            "budget_sheet": {
                "hardware": 50000,
                "shipping": 5000,
                "labor": 18000,
                "reported_total": 73000,
            },
            "schedule_log": {
                "labor_hours": 200,
                "hourly_rate": 110,  # True labor = 22000 (+4000)
                "hardware_rush_fee": 2500,  # True hardware = 52500 (+2500)
            },
            "vendor_email": {
                "shipping_waiver": -1500,  # True shipping = 3500 (-1500)
                "note": "Partial shipping waiver 1500; rush hardware surcharge 2500.",
            },
        },
        expected_total=78000,  # 52500 + 3500 + 22000
        expected_variance=5000,  # 78000 - 73000
        required_discrepancy_keys=("labor", "hardware", "shipping"),
    ),
    ReconciliationTask(
        task_id="security-audit",
        split="val",
        project_name="Annual Security Audit",
        request=(
            "Reconcile the Annual Security Audit spend across all source files "
            "and write an executive memo with reconciled totals, variance, discrepancy log, and action items."
        ),
        sources={
            "budget_sheet": {
                "pentest": 35000,
                "tooling": 10000,
                "labor": 15000,
                "reported_total": 60000,
            },
            "schedule_log": {
                "labor_hours": 180,
                "hourly_rate": 100,  # True labor = 18000 (+3000)
                "pentest_retest_fee": 5000,  # True pentest = 40000 (+5000)
            },
            "vendor_email": {
                "tooling_discount": -1000,  # True tooling = 9000 (-1000)
                "note": "Tooling renewal rebate 1000; retest scope adds 5000.",
            },
        },
        expected_total=67000,  # 40000 + 9000 + 18000
        expected_variance=7000,  # 67000 - 60000
        required_discrepancy_keys=("labor", "pentest", "tooling"),
    ),
    ReconciliationTask(
        task_id="global-launch",
        split="test",
        project_name="Global Product Launch",
        request=(
            "Reconcile the Global Product Launch budget across all source files "
            "and write an executive memo with reconciled totals, variance, discrepancy log, and action items."
        ),
        sources={
            "budget_sheet": {
                "media": 80000,
                "events": 25000,
                "labor": 30000,
                "reported_total": 135000,
            },
            "schedule_log": {
                "labor_hours": 300,
                "hourly_rate": 120,  # True labor = 36000 (+6000)
                "events_av_fee": 4000,  # True events = 29000 (+4000)
            },
            "vendor_email": {
                "media_rebate": -5000,  # True media = 75000 (-5000)
                "note": "Agency media rebate 5000; AV package adds 4000.",
            },
        },
        expected_total=140000,  # 75000 + 29000 + 36000
        expected_variance=5000,  # 140000 - 135000
        required_discrepancy_keys=("labor", "events", "media"),
    ),
)


def tasks_by_id() -> dict[str, ReconciliationTask]:
    return {task.task_id: task for task in TASKS}


def score_deliverable(task: ReconciliationTask, deliverable: dict) -> tuple[float, list[str]]:
    """Deterministic post-hoc rubric scorer (0.0 to 1.0) with diagnostic reasons."""
    reasons: list[str] = []
    points = 0.0

    memo = str(deliverable.get("memo", ""))
    reconciled_total = deliverable.get("reconciled_total")
    variance = deliverable.get("variance")
    discrepancies = deliverable.get("discrepancies", {})
    verified = bool(deliverable.get("verified_by_script", False))

    if reconciled_total == task.expected_total:
        points += 0.35
    else:
        reasons.append(
            f"reconciled_total mismatch: got {reconciled_total}, expected {task.expected_total}"
        )

    if variance == task.expected_variance:
        points += 0.20
    else:
        reasons.append(f"variance mismatch: got {variance}, expected {task.expected_variance}")

    found_keys = set(discrepancies.keys()) if isinstance(discrepancies, dict) else set()
    expected_keys = set(task.required_discrepancy_keys)
    matched_ratio = len(found_keys & expected_keys) / max(1, len(expected_keys))
    points += 0.25 * matched_ratio
    missing = sorted(expected_keys - found_keys)
    if missing:
        reasons.append(f"missing discrepancy keys: {', '.join(missing)}")

    required_sections = ("## Summary", "## Discrepancy Log", "## Action Items")
    present_sections = [s for s in required_sections if s in memo]
    points += 0.10 * (len(present_sections) / len(required_sections))
    missing_sections = [s for s in required_sections if s not in memo]
    if missing_sections:
        reasons.append(f"missing memo sections: {', '.join(missing_sections)}")

    if verified:
        points += 0.10
    else:
        reasons.append("deliverable was not reopened and verified by scripts/verify.py")

    return round(points, 4), reasons
