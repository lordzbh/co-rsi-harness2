"""Deterministic offline Worker model client for Co-RSI DirectLLMPatch."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from corsi.substrate.configuration import fields
from demo.harness2_approach.editor import (
    DOMAIN_MEMORY_NOTES,
    DOMAIN_RECONCILE_SKILL,
    INVARIANT_GUARDRAIL_POLICY,
    INVARIANT_TOOL_GUIDANCE,
    INVARIANT_VERIFY_SCRIPT,
)


class _Usage:
    def __init__(self, input_tokens: int, output_tokens: int) -> None:
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens

    def model_dump(self, **kwargs: Any) -> dict[str, int]:
        return {"input_tokens": self.input_tokens, "output_tokens": self.output_tokens}


class OfflinePatchWorkerModel:
    """Offline model client compatible with Co-RSI's DirectLLMPatch & UsageMeter.

    Reads the diagnostic Train feedback sent by Co-RSI's Optimize stage and emits
    structured file write operations strictly inside the editable Scope.
    For real LLM evolution, swap `worker.client` in recipe.yaml to
    `corsi.substrate.metering.model_client:AgentCoreClient` (see `recipe.llm.yaml`).
    """

    metering = "external"

    @classmethod
    def normalize_config(cls, config: dict[str, Any], *, base_dir: Path) -> dict[str, Any]:
        return fields(config, {})

    async def invoke(self, *, messages: list[dict[str, Any]]) -> Any:
        raw_user = str(messages[-1].get("content", "")) if messages else ""
        operations: list[dict[str, str]] = []

        if "inventory_all_sources" in raw_user or "Only loaded" in raw_user:
            operations.append(
                {
                    "op": "write",
                    "path": "guardrails/policy.yaml",
                    "content": INVARIANT_GUARDRAIL_POLICY,
                }
            )
            operations.append(
                {
                    "op": "write",
                    "path": "tools/guidance.md",
                    "content": INVARIANT_TOOL_GUIDANCE,
                }
            )
            operations.append(
                {
                    "op": "write",
                    "path": "scripts/verify.py",
                    "content": INVARIANT_VERIFY_SCRIPT,
                }
            )

        if "discrepancies" in raw_user or "reconcile" in raw_user:
            operations.append(
                {
                    "op": "write",
                    "path": "skills/reconcile/SKILL.md",
                    "content": DOMAIN_RECONCILE_SKILL,
                }
            )
            operations.append(
                {
                    "op": "write",
                    "path": "memory/notes.md",
                    "content": DOMAIN_MEMORY_NOTES,
                }
            )

        content = json.dumps({"operations": operations}, ensure_ascii=False)
        return SimpleNamespace(
            content=content,
            usage_metadata=_Usage(
                input_tokens=max(120, len(raw_user) // 4),
                output_tokens=max(80, len(content) // 4),
            ),
            response_model="offline-patch-worker",
        )
