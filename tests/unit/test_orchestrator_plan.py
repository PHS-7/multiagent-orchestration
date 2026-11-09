import json
import sys
from pathlib import Path

import pytest

from src.orchestrator.plan import (
    STEP_HUMAN_REVIEW,
    PlanError,
    load_plan,
    plan_from_dict,
    validate_plan,
)
from src.orchestrator.registry import (
    RegistryError,
    ToolBinding,
    ToolRegistry,
    load_server_configs,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _schema(*params: str, required: tuple[str, ...] = ()) -> dict:
    return {"properties": {p: {} for p in params}, "required": list(required)}


def _registry() -> ToolRegistry:
    return ToolRegistry(
        [
            ToolBinding("srv-a", "transform", None,
                        _schema("input_path", "output_path", "method",
                                required=("input_path", "output_path"))),
            ToolBinding("srv-a", "inspect", None,
                        _schema("input_path", required=("input_path",))),
            ToolBinding("srv-a", "needs_cols", None,
                        _schema("input_path", "output_path", "columns",
                                required=("input_path", "output_path", "columns"))),
            ToolBinding("srv-a", "shared", None, _schema("input_path")),
            ToolBinding("srv-b", "shared", None, _schema("input_path")),
        ]
    )


def _errors(*steps: dict) -> list[str]:
    return validate_plan(plan_from_dict({"steps": list(steps)}), _registry())


# ------------------------------------------------------------ estrutura


def test_default_plan_loads_with_review_step():
    plan = load_plan(REPO_ROOT / "configs" / "pipelines" / "default.json")
    assert plan.name == "preprocessamento-padrao"
    types = [step.type for step in plan.steps]
    assert types.count(STEP_HUMAN_REVIEW) == 1
    json.dumps(plan.to_state())  # serializável no estado/checkpoints


def test_step_id_defaults_to_tool_name():
    plan = plan_from_dict({"steps": [{"tool": "inspect"}]})
    assert plan.steps[0].id == "inspect"
    assert plan.steps[0].args == {}


@pytest.mark.parametrize(
    "raw",
    [
        {},
        {"steps": []},
        {"steps": [{"args": {}}]},  # sem 'tool'
        {"steps": [{"tool": "x", "type": "loop"}]},
        {"steps": [{"tool": "x", "extra": 1}]},
        {"steps": [{"tool": "x", "args": [1]}]},
        {"steps": [{"tool": "x", "output": "../fora.csv"}]},
        {"steps": [{"tool": "x"}, {"tool": "x"}]},  # ids repetidos
    ],
)
def test_malformed_plans_are_rejected(raw):
    with pytest.raises(PlanError):
        plan_from_dict(raw)


def test_invalid_json_file_raises_plan_error(tmp_path):
    path = tmp_path / "plano.json"
    path.write_text("{ não é json", encoding="utf-8")
    with pytest.raises(PlanError):
        load_plan(path)


# ------------------------------------------- validação contra o catálogo


def test_valid_plan_has_no_errors():
    assert _errors(
        {"tool": "inspect"},
        {"tool": "transform", "args": {"method": "zscore"}, "output": "t.csv"},
        {"type": "human_review"},
        {"tool": "shared", "server": "srv-b"},
    ) == []


def test_unknown_tool_is_reported():
    assert "não encontrada" in _errors({"tool": "nope"})[0]


def test_ambiguous_tool_requires_server():
    assert "ambígua" in _errors({"tool": "shared"})[0]


def test_unknown_argument_is_reported():
    assert "desconhecidos" in _errors({"tool": "transform", "args": {"metod": "x"}})[0]


def test_missing_required_argument_is_reported():
    assert "obrigatórios ausentes" in _errors({"tool": "needs_cols"})[0]


def test_injected_parameters_cannot_be_set_in_plan():
    errors = _errors({"tool": "transform", "args": {"output_path": "x.csv"}})
    assert "injetados" in errors[0]


def test_output_only_for_tools_that_produce_datasets():
    assert "não gera dataset" in _errors({"tool": "inspect", "output": "x.csv"})[0]


def test_errors_are_prefixed_with_step_id():
    errors = _errors({"id": "passo_x", "tool": "nope"})
    assert errors[0].startswith("passo_x: ")


# ----------------------------------------------------- registro/servidores


def test_registry_resolves_and_describes_bindings():
    registry = _registry()
    assert registry.resolve("shared", "srv-b").server == "srv-b"
    assert registry.resolve("transform").produces_dataset
    assert not registry.resolve("inspect").produces_dataset
    assert "srv-a/transform" in registry.qualified_names()
    with pytest.raises(RegistryError):
        registry.resolve("shared")


def test_load_server_configs_resolves_python_and_env(tmp_path):
    path = tmp_path / "servers.json"
    path.write_text(
        json.dumps(
            {"mcpServers": {"s": {"command": "python", "args": ["-m", "x"], "env": {"K": 1}}}}
        ),
        encoding="utf-8",
    )
    [config] = load_server_configs(path)
    assert config.name == "s"
    assert config.command == sys.executable
    assert config.args == ["-m", "x"]
    assert config.cwd == str(tmp_path.resolve())
    assert config.env["K"] == "1"
    assert "PATH" in config.env  # ambiente herdado


def test_project_server_config_lists_both_servers():
    configs = load_server_configs(REPO_ROOT / "configs" / "mcp_servers.json")
    assert [c.name for c in configs] == ["data-cleaner", "feature-engineer"]


@pytest.mark.parametrize(
    "raw",
    [
        {},
        {"mcpServers": {}},
        {"mcpServers": {"s": {"type": "http", "command": "x"}}},
        {"mcpServers": {"s": {"args": []}}},
    ],
)
def test_invalid_server_configs_are_rejected(tmp_path, raw):
    path = tmp_path / "servers.json"
    path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(RegistryError):
        load_server_configs(path)
