"""openJiuwen AgentRail implementations for dynamic skill loading and process guardrails."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import yaml
from openjiuwen.core.single_agent.rail.base import AgentRail


class SkillLoaderRail(AgentRail):
    """Loads directory skills from `<harness_dir>/skills/*/SKILL.md` into the agent context."""

    def __init__(self, harness_dir: Path, enabled_skills: list[str] | None = None) -> None:
        self.harness_dir = Path(harness_dir)
        self.enabled_skills = list(enabled_skills or [])
        self.loaded_skills: dict[str, str] = {}

    def init(self, agent: Any) -> None:
        skills_root = self.harness_dir / "skills"
        if not skills_root.is_dir():
            return
        for skill_file in sorted(skills_root.glob("*/SKILL.md")):
            name = skill_file.parent.name
            if self.enabled_skills and name not in self.enabled_skills:
                continue
            self.loaded_skills[name] = skill_file.read_text(encoding="utf-8").strip()

        workspace = agent.runtime_workspace
        workspace["skills"] = dict(self.loaded_skills)
        if self.loaded_skills:
            sections = [f"### Skill: {name}\n{body}" for name, body in self.loaded_skills.items()]
            workspace["system_prompt"] += "\n\n## Loaded Skills\n" + "\n\n".join(sections)

    def uninit(self, agent: Any) -> None:
        self.loaded_skills.clear()


class GuardrailAuditRail(AgentRail):
    """Enforces `guardrails/policy.yaml` and runs `scripts/verify.py` when enabled."""

    def __init__(self, harness_dir: Path) -> None:
        self.harness_dir = Path(harness_dir)
        self.policy: dict[str, Any] = {
            "inventory_all_sources": False,
            "require_reopen_verify": False,
            "require_structured_sections": False,
        }

    def init(self, agent: Any) -> None:
        policy_path = self.harness_dir / "guardrails" / "policy.yaml"
        if policy_path.is_file():
            loaded = yaml.safe_load(policy_path.read_text(encoding="utf-8")) or {}
            if isinstance(loaded, dict):
                self.policy.update(loaded)
        agent.runtime_workspace["guardrail_policy"] = dict(self.policy)

    def should_inventory_all_sources(self, tools_guidance: str, system_prompt: str) -> bool:
        if self.policy.get("inventory_all_sources"):
            return True
        combined = f"{tools_guidance}\n{system_prompt}".lower()
        return "all source" in combined or "inventory" in combined

    def should_reopen_verify(self, agent_config: dict[str, Any]) -> bool:
        return bool(self.policy.get("require_reopen_verify") or agent_config.get("require_verify_script"))

    def run_verify_script(self, deliverable: dict[str, Any], loaded_sources: dict[str, dict]) -> dict[str, Any]:
        script_path = self.harness_dir / "scripts" / "verify.py"
        if not script_path.is_file():
            return {"passed": False, "issues": ["scripts/verify.py not found"]}
        spec = importlib.util.spec_from_file_location("demo_candidate_verify", script_path)
        if spec is None or spec.loader is None:
            return {"passed": False, "issues": ["unable to load scripts/verify.py"]}
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        verify_fn = getattr(module, "verify_deliverable", None)
        if not callable(verify_fn):
            return {"passed": False, "issues": ["verify_deliverable() missing in scripts/verify.py"]}
        return dict(verify_fn(deliverable, loaded_sources))

    def uninit(self, agent: Any) -> None:
        return None
