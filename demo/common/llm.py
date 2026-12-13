"""Unified LLM adapter supporting deterministic offline simulation and real openJiuwen Model."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ModelReply:
    content: str
    input_tokens: int
    output_tokens: int
    model_name: str


def _reconcile_sources(loaded_sources: dict[str, dict], use_reconciliation_rules: bool) -> dict[str, Any]:
    """Compute reconciled figures strictly from the sources the agent actually read."""
    budget = dict(loaded_sources.get("budget_sheet", {}))
    reported_total = int(budget.get("reported_total", 0))
    line_items = {k: int(v) for k, v in budget.items() if k != "reported_total"}

    if not use_reconciliation_rules:
        return {
            "reconciled_total": reported_total,
            "variance": 0,
            "adjusted_items": line_items,
            "discrepancies": {},
        }

    schedule = loaded_sources.get("schedule_log", {})
    email = loaded_sources.get("vendor_email", {})
    adjusted = dict(line_items)
    discrepancies: dict[str, int] = {}

    if "labor_hours" in schedule and "hourly_rate" in schedule and "labor" in adjusted:
        true_labor = int(schedule["labor_hours"]) * int(schedule["hourly_rate"])
        delta = true_labor - adjusted["labor"]
        if delta != 0:
            adjusted["labor"] = true_labor
            discrepancies["labor"] = delta

    for source_map in (schedule, email):
        for key, value in source_map.items():
            if not isinstance(value, int) or key in ("labor_hours", "hourly_rate"):
                continue
            prefix = key.split("_", 1)[0]
            if prefix in adjusted:
                adjusted[prefix] += value
                discrepancies[prefix] = discrepancies.get(prefix, 0) + value

    reconciled_total = sum(adjusted.values())
    variance = reconciled_total - reported_total
    return {
        "reconciled_total": reconciled_total,
        "variance": variance,
        "adjusted_items": adjusted,
        "discrepancies": discrepancies,
    }


def _offline_generate_deliverable(
    *,
    system_prompt: str,
    user_payload: dict[str, Any],
    loaded_sources: dict[str, dict],
    policy: dict[str, Any],
) -> ModelReply:
    """Harness-faithful offline simulator: output quality directly reflects harness components."""
    prompt_lower = system_prompt.lower()
    has_reconcile_skill = (
        "hourly_rate" in prompt_lower
        or "cross-source" in prompt_lower
        or "reconcile" in prompt_lower and "discrepanc" in prompt_lower
    )
    has_section_structure = (
        bool(policy.get("require_structured_sections"))
        or ("## summary" in prompt_lower and "## discrepancy log" in prompt_lower)
    )

    calc = _reconcile_sources(loaded_sources, use_reconciliation_rules=has_reconcile_skill)
    project = user_payload.get("project_name", "Project")
    lines: list[str] = [f"# {project} Budget Memo"]

    if has_section_structure:
        lines.append("\n## Summary")
        lines.append(
            f"Reconciled total is {calc['reconciled_total']} (variance {calc['variance']:+d} vs budget sheet)."
        )
        lines.append("\n## Discrepancy Log")
        if calc["discrepancies"]:
            for key, delta in sorted(calc["discrepancies"].items()):
                lines.append(f"- {key}: {delta:+d}")
        else:
            lines.append("- No cross-source discrepancies identified.")
        lines.append("\n## Action Items")
        lines.append("- Confirm updated totals with finance and project stakeholders.")
    else:
        lines.append(f"\nReported total: {calc['reconciled_total']}.")
        lines.append("Budget review completed based on available records.")

    payload = {
        "memo": "\n".join(lines),
        "reconciled_total": calc["reconciled_total"],
        "variance": calc["variance"],
        "discrepancies": calc["discrepancies"],
    }
    encoded = json.dumps(payload, ensure_ascii=False)
    input_tokens = max(80, len(system_prompt) // 4 + len(json.dumps(loaded_sources)) // 4)
    output_tokens = max(40, len(encoded) // 4)
    return ModelReply(
        content=encoded,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        model_name="offline-harness-simulator",
    )


async def _real_openjiuwen_invoke(system_prompt: str, user_message: str) -> ModelReply:
    """Invoke a real OpenAI-compatible LLM through openJiuwen's Model API."""
    from openjiuwen.core.foundation.llm import (
        Model,
        ModelClientConfig,
        ModelRequestConfig,
        SystemMessage,
        UserMessage,
    )

    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    api_base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").strip()
    model_name = os.environ.get("MODEL_NAME", "gpt-4o-mini").strip()
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is required when running in --mode llm")

    client = Model(
        model_client_config=ModelClientConfig(
            client_provider="OpenAI",
            api_key=api_key,
            api_base=api_base,
            timeout=60,
            max_retries=1,
            verify_ssl=True,
        ),
        model_config=ModelRequestConfig(model=model_name, temperature=0.0, max_tokens=1200),
    )
    response = await client.invoke(
        messages=[
            SystemMessage(content=system_prompt),
            UserMessage(content=user_message),
        ]
    )
    content = str(getattr(response, "content", "") or "")
    usage = getattr(response, "usage_metadata", None)
    in_tok = int(getattr(usage, "input_tokens", 0) or 0)
    out_tok = int(getattr(usage, "output_tokens", 0) or 0)
    return ModelReply(content=content, input_tokens=in_tok, output_tokens=out_tok, model_name=model_name)


def parse_json_payload(raw_text: str) -> dict[str, Any]:
    """Extract a JSON object from model output, tolerating fenced markdown blocks."""
    cleaned = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    return {"memo": raw_text, "reconciled_total": None, "variance": None, "discrepancies": {}}


async def generate_deliverable(
    *,
    mode: str,
    system_prompt: str,
    user_payload: dict[str, Any],
    loaded_sources: dict[str, dict],
    policy: dict[str, Any],
) -> tuple[dict[str, Any], ModelReply]:
    """Draft the structured deliverable using either offline mode or real openJiuwen Model."""
    if mode == "llm":
        user_prompt = (
            "Return STRICT JSON with keys: memo (markdown string), reconciled_total (int), "
            "variance (int), discrepancies (object mapping category name to signed int delta).\n\n"
            f"Task:\n{json.dumps(user_payload, ensure_ascii=False, indent=2)}\n\n"
            f"Loaded Sources:\n{json.dumps(loaded_sources, ensure_ascii=False, indent=2)}"
        )
        reply = await _real_openjiuwen_invoke(system_prompt, user_prompt)
        return parse_json_payload(reply.content), reply

    reply = _offline_generate_deliverable(
        system_prompt=system_prompt,
        user_payload=user_payload,
        loaded_sources=loaded_sources,
        policy=policy,
    )
    return parse_json_payload(reply.content), reply
