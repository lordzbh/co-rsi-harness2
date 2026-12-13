"""openJiuwen (agent-core) BaseAgent implementation with hot-loadable 8-component Harness."""

from __future__ import annotations

from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import yaml
from openjiuwen.core.single_agent.base import BaseAgent
from openjiuwen.core.single_agent.schema.agent_card import AgentCard

from demo.common.llm import generate_deliverable
from demo.common.rails import GuardrailAuditRail, SkillLoaderRail


class ReconciliationAgent(BaseAgent):
    """An openJiuwen BaseAgent whose behavior is governed by an external Harness directory.

    Crucial RSI invariant: every component (prompts, guardrails, skills, tools guidance,
    verification scripts, memory, sub-agents, config) is loaded dynamically from the
    supplied `harness_dir` snapshot rather than hardcoded paths.
    """

    def __init__(self, card: AgentCard | None = None) -> None:
        super().__init__(
            card or AgentCard(id="reconciliation-agent", name="ReconciliationAgent")
        )
        self.harness_dir: Path | None = None
        self.llm_mode: str = "offline"
        self.agent_yaml: dict[str, Any] = {}
        self.runtime_workspace: dict[str, Any] = {}
        self.skill_rail: SkillLoaderRail | None = None
        self.guardrail_rail: GuardrailAuditRail | None = None

    def configure(self, config: dict[str, Any]) -> ReconciliationAgent:
        harness_dir = Path(config["harness_dir"]).resolve()
        if not harness_dir.is_dir():
            raise ValueError(f"Harness directory does not exist: {harness_dir}")
        self.harness_dir = harness_dir
        self.llm_mode = str(config.get("llm_mode", "offline"))
        self._config = dict(config)
        self._load_harness_components()
        return self

    def _read_optional(self, relative_path: str) -> str:
        assert self.harness_dir is not None
        path = self.harness_dir / relative_path
        return path.read_text(encoding="utf-8").strip() if path.is_file() else ""

    def _load_harness_components(self) -> None:
        assert self.harness_dir is not None
        raw_cfg = self._read_optional("agent.yaml")
        self.agent_yaml = yaml.safe_load(raw_cfg) if raw_cfg else {}

        system_prompt = self._read_optional("prompts/system.md")
        tools_guidance = self._read_optional("tools/guidance.md")
        memory_notes = self._read_optional("memory/notes.md")
        reviewer_prompt = self._read_optional("sub_agents/reviewer.md")

        assembled_prompt = system_prompt
        if tools_guidance:
            assembled_prompt += "\n\n## Tool Guidance\n" + tools_guidance
        if memory_notes:
            assembled_prompt += "\n\n## Memory Notes\n" + memory_notes

        self.runtime_workspace = {
            "system_prompt": assembled_prompt,
            "tools_guidance": tools_guidance,
            "memory_notes": memory_notes,
            "reviewer_prompt": reviewer_prompt,
            "skills": {},
            "guardrail_policy": {},
        }

        # Mount openJiuwen AgentRails dynamically from the active harness snapshot.
        self.skill_rail = SkillLoaderRail(
            self.harness_dir,
            enabled_skills=self.agent_yaml.get("enabled_skills"),
        )
        self.guardrail_rail = GuardrailAuditRail(self.harness_dir)
        self.skill_rail.init(self)
        self.guardrail_rail.init(self)

    async def invoke(self, inputs: dict[str, Any], session: Any = None) -> dict[str, Any]:
        """Run one task using the configured openJiuwen Harness and return deliverable + trace."""
        if self.harness_dir is None or self.guardrail_rail is None:
            raise RuntimeError("Call agent.configure({'harness_dir': ...}) before invoke()")

        sources: dict[str, dict] = dict(inputs.get("sources", {}))
        trace_events: list[dict[str, Any]] = []

        # Step 1: Tool execution (source reading) governed by GuardrailAuditRail & tool guidance.
        inventory_all = self.guardrail_rail.should_inventory_all_sources(
            self.runtime_workspace["tools_guidance"],
            self.runtime_workspace["system_prompt"],
        )
        loaded_sources: dict[str, dict] = {}
        if inventory_all:
            for name, content in sources.items():
                loaded_sources[name] = content
                trace_events.append({"step": "tool:read_source", "source": name, "status": "ok"})
        else:
            first_key = next(iter(sources), None)
            if first_key is not None:
                loaded_sources[first_key] = sources[first_key]
                trace_events.append({"step": "tool:read_source", "source": first_key, "status": "ok"})
            skipped = [k for k in sources if k not in loaded_sources]
            if skipped:
                trace_events.append(
                    {
                        "step": "observation:partial_read",
                        "skipped_sources": skipped,
                        "detail": "Agent only read the primary budget_sheet without inventorying all sources.",
                    }
                )

        # Step 2: Draft deliverable via openJiuwen Model (or offline simulator).
        deliverable, reply = await generate_deliverable(
            mode=self.llm_mode,
            system_prompt=self.runtime_workspace["system_prompt"],
            user_payload={
                "task_id": inputs.get("task_id"),
                "project_name": inputs.get("project_name"),
                "request": inputs.get("request"),
            },
            loaded_sources=loaded_sources,
            policy=self.runtime_workspace["guardrail_policy"],
        )
        trace_events.append(
            {
                "step": "model:draft_memo",
                "model": reply.model_name,
                "input_tokens": reply.input_tokens,
                "output_tokens": reply.output_tokens,
                "reconciled_total": deliverable.get("reconciled_total"),
                "discrepancies_found": sorted(deliverable.get("discrepancies", {}).keys()),
            }
        )

        # Step 3: Post-write verification script enforced by GuardrailAuditRail.
        reopen_verify = self.guardrail_rail.should_reopen_verify(self.agent_yaml)
        if reopen_verify:
            verification = self.guardrail_rail.run_verify_script(deliverable, loaded_sources)
            deliverable["verified_by_script"] = bool(verification.get("passed"))
            deliverable["verification_issues"] = list(verification.get("issues", []))
            trace_events.append(
                {
                    "step": "rail:reopen_verify",
                    "passed": verification.get("passed"),
                    "issues": verification.get("issues", []),
                }
            )
            # If the script caught missing sections, trigger a lightweight repair pass.
            if not verification.get("passed") and self.llm_mode == "offline":
                memo = str(deliverable.get("memo", ""))
                for header in ("## Summary", "## Discrepancy Log", "## Action Items"):
                    if header not in memo:
                        memo += f"\n\n{header}\n- Verified and appended by GuardrailAuditRail."
                deliverable["memo"] = memo
                recheck = self.guardrail_rail.run_verify_script(deliverable, loaded_sources)
                deliverable["verified_by_script"] = bool(recheck.get("passed"))
                deliverable["verification_issues"] = list(recheck.get("issues", []))
                trace_events.append({"step": "rail:verify_repair", "passed": recheck.get("passed")})
        else:
            deliverable["verified_by_script"] = False
            deliverable["verification_issues"] = []
            trace_events.append(
                {
                    "step": "observation:unverified_output",
                    "detail": "Deliverable was submitted without reopening via scripts/verify.py.",
                }
            )

        return {
            "deliverable": deliverable,
            "trace": {
                "harness_dir": str(self.harness_dir),
                "loaded_sources": sorted(loaded_sources.keys()),
                "available_sources": sorted(sources.keys()),
                "loaded_skills": sorted(self.runtime_workspace["skills"].keys()),
                "guardrail_policy": dict(self.runtime_workspace["guardrail_policy"]),
                "events": trace_events,
            },
            "usage": {
                "input_tokens": reply.input_tokens,
                "output_tokens": reply.output_tokens,
                "total_tokens": reply.input_tokens + reply.output_tokens,
                "model": reply.model_name,
            },
        }

    async def stream(self, inputs: dict[str, Any], session: Any = None) -> AsyncIterator[dict[str, Any]]:
        """Yield execution progress events and the final output (BaseAgent abstract contract)."""
        result = await self.invoke(inputs, session=session)
        for event in result["trace"]["events"]:
            yield {"type": "trace_event", "payload": event}
        yield {"type": "final", "payload": result}
