"""Co-RSI SnapshotTarget bridging the shared openJiuwen (agent-core) ReconciliationAgent."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from corsi.adapters.targets.base import SnapshotTarget
from corsi.substrate.configuration import fields
from demo.common.agent import ReconciliationAgent


class OpenJiuwenReconciliationTarget(SnapshotTarget):
    """Materializes a Co-RSI candidate snapshot and runs our openJiuwen BaseAgent on it."""

    execution_timeout = 60
    retry_safe = True

    @classmethod
    def normalize_config(cls, config: dict[str, Any], *, base_dir: Path) -> dict[str, Any]:
        result = fields(config, {"llm_mode": "offline"})
        if result["llm_mode"] not in ("offline", "llm"):
            raise ValueError("llm_mode must be 'offline' or 'llm'")
        return result

    def run_candidate(self, candidate: Path, snapshot_id: str, task: Any, *, timeout: float) -> dict[str, Any]:
        agent = ReconciliationAgent().configure(
            {
                "harness_dir": str(candidate),
                "llm_mode": self.config.get("llm_mode", "offline"),
            }
        )
        result = asyncio.run(agent.invoke(dict(task.public_input)))
        usage = result["usage"]
        return {
            "status": "completed",
            "output": {
                "deliverable": result["deliverable"],
                "trace": result["trace"],
            },
            "token_usage": {
                "input_tokens": int(usage.get("input_tokens", 0)),
                "output_tokens": int(usage.get("output_tokens", 0)),
            },
        }
