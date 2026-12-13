"""Post-write verification script executed by GuardrailAuditRail when enabled."""

from __future__ import annotations


def verify_deliverable(deliverable: dict, loaded_sources: dict) -> dict:
    """Basic initial verifier (only checks non-empty memo)."""
    memo = str(deliverable.get("memo", "")).strip()
    issues: list[str] = []
    if not memo:
        issues.append("memo is empty")
    return {"passed": not issues, "issues": issues}
