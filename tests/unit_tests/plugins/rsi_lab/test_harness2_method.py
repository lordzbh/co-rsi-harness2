# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""RSI Lab exposes Harness2 as an Experimental method and keeps GEPA switching clean."""

import shutil

import pytest
import yaml

from tests.support.paths import PROJECT
from tests.support.rsi_lab import PLUGIN, load

BASE = "examples/searchqa/recipe.yaml"
HARNESS2_FORM = dict(
    base=BASE,
    name="searchqa-harness2",
    method="harness2",
    max_attempts=2,
    training_mode="attempts",
    editable_paths=["prompts/system.md"],
    method_config={"recursion_mode": "parallel", "k": 1, "max_tasks": 2},
)


def _copy_workspace(tmp_path):
    shutil.copytree(PROJECT / "corsi", tmp_path / "corsi", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    shutil.copytree(PROJECT / "examples" / "searchqa", tmp_path / "examples" / "searchqa")
    return tmp_path


@pytest.fixture
def lab_root(tmp_path):
    return _copy_workspace(tmp_path)


@pytest.fixture
def core():
    api = load("lab_api_harness2", PLUGIN / "tools/rsi_lab_api.py")
    return api.load_core()


@pytest.fixture
def api():
    return load("lab_api_harness2_dispatch", PLUGIN / "tools/rsi_lab_api.py")


def _dump(content):
    return yaml.safe_load(content)


def _assert_clean_harness2(config):
    text = yaml.safe_dump(config, allow_unicode=True, sort_keys=False)
    assert config["orchestrator"]["use"] == "harness2"
    assert "preset" not in config["orchestrator"]
    assert "gepa_instruction" not in text
    assert "population_admission_gate" not in text
    operators = config["orchestrator"].get("operators") or {}
    uses = {binding.get("use") for binding in operators.values() if isinstance(binding, dict)}
    assert "gepa_instruction" not in uses
    assert "population_admission_gate" not in uses


def _assert_clean_gepa(config):
    orchestrator = config["orchestrator"]
    assert orchestrator["use"] == "population"
    operators = orchestrator.get("operators") or {}
    uses = {binding.get("use") for binding in operators.values() if isinstance(binding, dict)}
    dumped_ops = yaml.safe_dump(operators, allow_unicode=True, sort_keys=False)
    assert "harness2" not in dumped_ops
    assert not any(str(name).startswith("harness2_") for name in uses)


def test_bootstrap_method_templates_include_experimental_harness2(api, lab_root):
    payload = api.dispatch("GET", "/api/bootstrap", query={"root": str(lab_root)})
    assert payload["success"] is True
    templates = {item["id"]: item for item in payload["method_templates"]}
    assert "harness2" in templates
    assert templates["harness2"]["maturity"] == "Experimental"
    assert templates["harness2"]["default_config"]["recursion_mode"] == "parallel"
    assert templates["harness2"]["default_config"]["k"] == 1
    assert templates["harness2"]["default_config"]["max_tasks"] == 4
    assert templates["gepa"]["maturity"] == "GA"


def test_searchqa_smoke_row_marks_harness2_available(core, lab_root):
    catalog = {row["path"]: row for row in core.list_experiments(lab_root)}
    row = catalog[BASE]
    assert row["method"] == "gepa"
    assert row["method_availability"]["harness2"]["available"] is True
    assert row["method_availability"]["gepa"]["available"] is True


def test_preview_and_save_harness2_with_editable_paths_and_method_config(core, lab_root):
    preview = core.create_experiment(lab_root, {**HARNESS2_FORM, "action": "preview-yaml"})
    preview_config = _dump(preview["content"])
    _assert_clean_harness2(preview_config)
    assert preview_config["orchestrator"]["config"]["recursion_mode"] == "parallel"
    assert preview_config["orchestrator"]["config"]["k"] == 1
    assert preview_config["orchestrator"]["config"]["max_tasks"] == 2
    modules = preview_config["scope"].get("modules") or {}
    scoped_files = [path for paths in modules.values() for path in (paths or [])]
    assert "prompts/system.md" in scoped_files or preview_config["scope"].get("editable") == ["prompts/system.md"]

    saved = core.create_experiment(lab_root, HARNESS2_FORM)
    saved_config = core.load_mapping(lab_root / saved["path"])[0]
    _assert_clean_harness2(saved_config)
    assert core._experiment_method(saved_config) == "harness2"


def test_illegal_method_config_is_rejected_before_run_records(core, lab_root):
    jobs_before = dict(core.read_jobs(lab_root)["jobs"])
    with pytest.raises(core.LabError) as unknown:
        core.create_experiment(
            lab_root,
            {**HARNESS2_FORM, "name": "bad-key", "method_config": {"recursion_mode": "parallel", "seed": 1}},
        )
    assert unknown.value.code == "METHOD_CONFIG_INVALID"

    with pytest.raises(core.LabError) as bad_k:
        core.create_experiment(
            lab_root,
            {**HARNESS2_FORM, "name": "bad-k", "method_config": {"k": 0}},
        )
    assert bad_k.value.code == "METHOD_CONFIG_INVALID"

    with pytest.raises(core.LabError) as bad_mode:
        core.create_experiment(
            lab_root,
            {**HARNESS2_FORM, "name": "bad-mode", "method_config": {"recursion_mode": "diagonal"}},
        )
    assert bad_mode.value.code == "METHOD_CONFIG_INVALID"

    generated = lab_root / "local_runs"
    yaml_files = list(generated.rglob("*.yaml")) if generated.exists() else []
    assert yaml_files == []
    assert dict(core.read_jobs(lab_root)["jobs"]) == jobs_before
    assert not (lab_root / "local_runs" / "bad-key").exists()


def test_switch_from_harness2_back_to_gepa_is_clean(core, lab_root):
    harness = core.create_experiment(lab_root, {**HARNESS2_FORM, "action": "preview-yaml"})
    _assert_clean_harness2(_dump(harness["content"]))
    gepa = core.create_experiment(
        lab_root,
        dict(
            base=BASE,
            name="searchqa-gepa-back",
            method="gepa",
            max_attempts=1,
            training_mode="attempts",
            action="preview-yaml",
        ),
    )
    _assert_clean_gepa(_dump(gepa["content"]))


def test_assistant_plans_harness2_from_gepa_template_and_switches_back(core, lab_root):
    assistant = load(
        "lab_assistant_harness2",
        PROJECT / "corsi/lab/tools/rsi_lab_experiment_assistant.py",
    )
    catalog = assistant._catalog(core, lab_root)
    methods = {item["id"] for item in core.list_method_templates(lab_root)}
    form, row = assistant.validate_plan(
        {"base": BASE, "max_attempts": 2, "method": "harness2"},
        catalog,
        methods,
        "jobharness2plan01",
    )
    assert form["method"] == "harness2"
    assert row["method_availability"]["harness2"]["available"] is True
    preview = assistant._preview(core, lab_root, form)
    _assert_clean_harness2(_dump(preview))
    saved = core.create_experiment(lab_root, form)
    _assert_clean_harness2(core.load_mapping(lab_root / saved["path"])[0])

    gepa_form, _ = assistant.validate_plan(
        {"base": BASE, "max_attempts": 1, "method": "gepa", "num_epochs": 1},
        catalog,
        methods,
        "jobharness2plan01",
    )
    gepa_preview = assistant._preview(core, lab_root, gepa_form)
    _assert_clean_gepa(_dump(gepa_preview))

    with pytest.raises(ValueError, match="仅 GEPA"):
        assistant.validate_plan(
            {"base": BASE, "max_attempts": 1, "method": "harness2", "num_epochs": 1},
            catalog,
            methods,
            "jobharness2plan01",
        )


def test_existing_gepa_preview_still_works(core, lab_root):
    preview = core.create_experiment(
        lab_root,
        dict(base=BASE, name="searchqa-gepa", method="gepa", max_attempts=1, training_mode="attempts", action="preview-yaml"),
    )
    config = _dump(preview["content"])
    assert config["orchestrator"]["use"] == "population"
    catalog = {row["path"]: row for row in core.list_experiments(lab_root)}
    assert catalog[BASE]["method_availability"]["gepa"]["available"] is True
    assert catalog[BASE]["method_availability"]["ahe"]["available"] in (True, False)
