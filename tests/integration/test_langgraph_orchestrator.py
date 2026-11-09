import ast
import asyncio
import json
import tempfile
from pathlib import Path

import pandas as pd
import pytest

from src.orchestrator import graph as graph_module
from src.orchestrator.checkpoints import SqliteStateStore
from src.orchestrator.graph import run_orchestrator
from src.orchestrator.plan import load_plan, plan_from_dict
from src.orchestrator.registry import connect_clients, load_server_configs
from src.servers.data_cleaner import server as data_cleaner_server
from src.servers.feature_engineer import server as feature_engineer_server

REPO_ROOT = Path(__file__).resolve().parents[2]
SERVERS_PATH = REPO_ROOT / "configs" / "mcp_servers.json"
DEFAULT_PLAN_PATH = REPO_ROOT / "configs" / "pipelines" / "default.json"
EXTRA_SERVER = REPO_ROOT / "tests" / "fixtures" / "extra_mcp_server.py"
ORCHESTRATOR_DIR = REPO_ROOT / "src" / "orchestrator"

DATA_CLEANER_TOOLS = {
    "profile_dataset",
    "remove_duplicates",
    "impute_missing_values",
    "validate_missing_values",
}


def _server_configs(path: Path = SERVERS_PATH):
    return load_server_configs(path, cwd=REPO_ROOT)


def _default_plan():
    return load_plan(DEFAULT_PLAN_PATH)


def _sample_df() -> pd.DataFrame:
    # linha 0 == linha 1 (duplicata); 'age' com nulo; 'city' categórica
    return pd.DataFrame(
        {"age": [20.0, 20.0, None, 40.0], "city": ["sp", "sp", "rj", "mg"]}
    )


def _write_sample(workdir: Path) -> Path:
    csv = workdir / "in.csv"
    _sample_df().to_csv(csv, index=False)
    return csv


def _imported_modules(module) -> set[str]:
    tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
    return names


async def _run_once(plan, *, csv=None, human_decision="approve", configs=None):
    workdir = Path(tempfile.mkdtemp())
    csv = csv or _write_sample(workdir)
    async with connect_clients(configs or _server_configs()) as clients:
        return await run_orchestrator(
            clients, str(csv), str(workdir / "out"), plan=plan,
            human_decision=human_decision, thread_id="run",
        )


async def _approve_runs():
    workdir = Path(tempfile.mkdtemp())
    csv = _write_sample(workdir)
    store = SqliteStateStore(workdir / "checkpoints.sqlite")
    plan = _default_plan()
    async with connect_clients(_server_configs()) as clients:
        first = await run_orchestrator(
            clients, str(csv), str(workdir / "out1"), plan=plan,
            human_decision="approve", thread_id="run-1", state_store=store,
        )
        second = await run_orchestrator(
            clients, str(csv), str(workdir / "out2"), plan=plan,
            human_decision="approve", thread_id="run-2",
        )
    return {"first": first, "second": second, "store": store, "input": csv}


async def _error_run():
    workdir = Path(tempfile.mkdtemp())
    missing = workdir / "does_not_exist.csv"  # nunca criado
    return await _run_once(_default_plan(), csv=missing)


async def _extension_run(tmp_path: Path):
    """Acrescenta um servidor e um passo SÓ por configuração (sem tocar no código)."""
    servers = json.loads(SERVERS_PATH.read_text(encoding="utf-8"))
    servers["mcpServers"]["extra"] = {"command": "python", "args": [str(EXTRA_SERVER)]}
    servers_path = tmp_path / "servers.json"
    servers_path.write_text(json.dumps(servers), encoding="utf-8")

    plan = json.loads(DEFAULT_PLAN_PATH.read_text(encoding="utf-8"))
    plan["steps"].insert(
        1, {"id": "drop_city", "tool": "drop_columns", "args": {"columns": ["city"]}}
    )
    return await _run_once(plan_from_dict(plan), configs=_server_configs(servers_path))


@pytest.fixture(scope="module")
def approve_runs():
    return asyncio.run(_approve_runs())


@pytest.fixture(scope="module")
def reject_result():
    return asyncio.run(_run_once(_default_plan(), human_decision="reject"))


@pytest.fixture(scope="module")
def error_result():
    return asyncio.run(_error_run())


# 1. executa o fluxo mínimo usando Data Cleaner via MCP
def test_runs_minimal_flow_via_mcp(approve_runs):
    state = approve_runs["first"]
    assert state["status"] == "completed"
    assert DATA_CLEANER_TOOLS <= set(state["operations"])


# 2. o dataset original não é sobrescrito
def test_does_not_overwrite_input(approve_runs):
    reloaded = pd.read_csv(approve_runs["input"])
    assert len(reloaded) == 4
    assert reloaded["age"].isna().sum() == 1


# 3. o estado final contém reports com as operações executadas
def test_reports_contain_executed_operations(approve_runs):
    reports = approve_runs["first"]["reports"]
    operations_in_reports = {report["operation"] for report in reports}
    assert DATA_CLEANER_TOOLS <= operations_in_reports
    json.dumps(reports)  # relatórios agregados são serializáveis


# 4. human_review aprova e permite continuação (Feature Engineer roda)
def test_human_review_approve_continues(approve_runs):
    operations = approve_runs["first"]["operations"]
    assert "human_review" in operations
    assert "normalize_numeric_columns" in operations
    assert "encode_categorical_columns" in operations


# 5. human_review com rejeição encerra o fluxo de forma controlada
def test_human_review_reject_stops_flow(reject_result):
    assert reject_result["status"] == "rejected_by_human"
    assert "human_review" in reject_result["operations"]
    # após rejeição, etapas de Feature Engineer não executam (embora disponíveis)
    assert "normalize_numeric_columns" not in reject_result["operations"]
    assert "encode_categorical_columns" not in reject_result["operations"]
    assert "feature-engineer/normalize_numeric_columns" in reject_result["available_tools"]


# 6. erros de ferramenta MCP são registrados no estado
def test_tool_errors_are_recorded(error_result):
    assert error_result["status"] == "failed"
    assert error_result["errors"], "erros deveriam ser registrados no estado"
    assert any("inspect_dataset" in err for err in error_result["errors"])


# 7. graph.py não importa diretamente módulos tools.py dos servidores
def test_graph_does_not_import_server_tools():
    modules = _imported_modules(graph_module)
    assert not any(name.startswith("src.servers") for name in modules)
    assert not any("tools" in name and "servers" in name for name in modules)
    # e usa o cliente MCP (orquestração via protocolo)
    assert any("mcp_client" in name for name in modules)


# 8. o fluxo retorna final_dataset_path
def test_returns_final_dataset_path(approve_runs):
    final_path = approve_runs["first"]["final_dataset_path"]
    assert final_path is not None
    assert Path(final_path).is_file()
    assert final_path.endswith("04_encoded.csv")


# 9. execução reproduzível sem LLM real (determinística)
def test_reproducible_without_llm(approve_runs):
    first, second = approve_runs["first"], approve_runs["second"]
    assert first["operations"] == second["operations"]
    assert first["status"] == second["status"] == "completed"


# extra: checkpoint/persistência de estado em SQLite
def test_state_checkpoints_persisted_to_sqlite(approve_runs):
    store = approve_runs["store"]
    assert store.count("run-1") > 0
    latest = store.load_latest("run-1")
    assert latest is not None
    assert latest["status"] == "completed"
    assert latest["step_index"] == len(latest["plan"])  # plano executado até o fim


# --------------------------------------------- desacoplamento e extensibilidade


# 10. as ferramentas executadas vêm da descoberta dinâmica (tools/list)
def test_tools_are_discovered_dynamically(approve_runs):
    available = set(approve_runs["first"]["available_tools"])
    assert {f"data-cleaner/{tool}" for tool in DATA_CLEANER_TOOLS} <= available
    assert "feature-engineer/encode_categorical_columns" in available


# 11. plano inválido falha na validação, antes de executar qualquer ferramenta
def test_invalid_plan_fails_before_any_tool_runs():
    plan = plan_from_dict(
        {
            "steps": [
                {"tool": "profile_dataset"},
                {"tool": "does_not_exist"},
                {"tool": "normalize_numeric_columns", "args": {"metod": "zscore"}},
            ]
        }
    )
    state = asyncio.run(_run_once(plan))
    assert state["status"] == "failed"
    assert state["reports"] == []
    assert state["operations"] == ["validate_plan", "finalize"]
    errors = " ".join(state["errors"])
    assert "does_not_exist" in errors
    assert "metod" in errors


# 12. novo servidor + nova ferramenta entram apenas por configuração
def test_new_server_and_tool_added_without_orchestrator_changes(tmp_path):
    state = asyncio.run(_extension_run(tmp_path))
    assert state["status"] == "completed", state["errors"]
    assert "extra/drop_columns" in state["available_tools"]
    assert state["operations"].index("drop_columns") < state["operations"].index(
        "remove_duplicates"
    )
    final = pd.read_csv(state["final_dataset_path"])
    assert not any(column.startswith("city") for column in final.columns)


# 13. o código do orquestrador não referencia ferramentas nem servidores concretos
def test_orchestrator_code_has_no_concrete_tool_or_server_names():
    concrete = {
        tool.__name__
        for server in (data_cleaner_server, feature_engineer_server)
        for tool in server._TOOLS
    }
    concrete |= {"data-cleaner", "feature-engineer", "data_cleaner", "feature_engineer"}
    for source in sorted(ORCHESTRATOR_DIR.glob("*.py")):
        tree = ast.parse(source.read_text(encoding="utf-8"))
        literals = [
            node.value
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and isinstance(node.value, str)
        ]
        found = {name for name in concrete for text in literals if name in text}
        assert not found, f"{source.name} referencia {sorted(found)}"
