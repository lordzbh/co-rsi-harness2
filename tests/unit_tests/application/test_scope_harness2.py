"""Harness2 any-scope contract for query_experiment_scope (frozen for developer B).

These tests build their own method_policies fixture and never modify
corsi/lab/lab_method_defaults.yaml (developer B's exclusive file).
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
import yaml

from corsi.application.experiment import load_experiment
from corsi.application.recipe.scope import query_experiment_scope
from corsi.orchestration.presets import load_preset_recipe
from tests.support.paths import PROJECT

LAB_DEFAULTS = PROJECT / "corsi" / "lab" / "lab_method_defaults.yaml"


def _harness2_policy():
    preset = load_preset_recipe("harness2")
    return dict(
        scope=dict(
            editable=["prompt", "skill", "tool", "code", "config"],
            readonly=[],
            modules=dict(instructions=["prompts/system.md"]),
        ),
        orchestrator=preset["orchestrator"],
        loop=preset.get("loop", {}),
    )


@pytest.fixture
def method_policies():
    return {"harness2": _harness2_policy()}


@pytest.fixture
def searchqa_template():
    return load_experiment(PROJECT / "examples" / "searchqa" / "recipe.yaml")["config"]


def test_harness2_editable_paths_allowed(method_policies, searchqa_template):
    result = query_experiment_scope(
        searchqa_template,
        method_policies,
        base_dir=PROJECT,
        method="harness2",
        expand=True,
        editable_paths=["prompts/system.md"],
    )
    assert result["methods"]["harness2"]["available"] is True
    assert result["selection"]["kind"] == "files"
    assert result["selection"]["available"] is True
    chosen = [entry["path"] for entry in result["selection"]["files"]]
    assert "prompts/system.md" in chosen


def test_harness2_expand_false_protection(method_policies, searchqa_template):
    with pytest.raises(ValueError, match="展开编辑范围"):
        query_experiment_scope(
            searchqa_template,
            method_policies,
            base_dir=PROJECT,
            method="harness2",
            expand=False,
            editable_paths=["prompts/system.md"],
        )


def test_harness2_illegal_path_rejected(method_policies, searchqa_template):
    result = query_experiment_scope(
        searchqa_template,
        method_policies,
        base_dir=PROJECT,
        method="harness2",
        expand=True,
        editable_paths=["docs/secret.md"],
    )
    assert result["methods"]["harness2"]["available"] is False
    assert "编辑范围" in result["methods"]["harness2"]["reason"]
    assert "docs/secret.md" in result["methods"]["harness2"]["reason"]


def test_generalized_message_not_ahe_only(method_policies, searchqa_template):
    with pytest.raises(ValueError) as excinfo:
        query_experiment_scope(
            searchqa_template,
            method_policies,
            base_dir=PROJECT,
            method="harness2",
            expand=False,
            editable_paths=["prompts/system.md"],
        )
    message = str(excinfo.value)
    assert "harness2" in message
    assert "只有 AHE" not in message


def test_non_any_scope_method_still_rejected(searchqa_template):
    gepa_policy = dict(
        scope=dict(editable=["prompt"], readonly=[], modules=dict(instruction=["prompts/system.md"])),
        orchestrator=load_preset_recipe("gepa")["orchestrator"],
    )
    with pytest.raises(ValueError, match="editable: any"):
        query_experiment_scope(
            searchqa_template,
            {"gepa": gepa_policy},
            base_dir=PROJECT,
            method="gepa",
            expand=True,
            editable_paths=["prompts/system.md"],
        )


def test_lab_method_defaults_untouched():
    before = hashlib.sha256(LAB_DEFAULTS.read_bytes()).hexdigest()
    policies = yaml.safe_load(LAB_DEFAULTS.read_text(encoding="utf-8"))
    assert "harness2" not in policies
    after = hashlib.sha256(LAB_DEFAULTS.read_bytes()).hexdigest()
    assert before == after
