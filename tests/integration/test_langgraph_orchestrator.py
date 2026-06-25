import ast
import asyncio
import json
import os
import tempfile
from pathlib import Path

import pandas as pd
import pytest

from src.orchestrator import graph as graph_module
from src.orchestrator.checkpoints import SqliteStateStore
from src.orchestrator.graph import run_orchestrator
from src.orchestrator.mcp_client import MCPToolClient, python_module_server

REPO_ROOT = Path(__file__).resolve().parents[2]

DATA_CLEANER_TOOLS = {
    "profile_dataset",
    "remove_duplicates",
    "impute_missing_values",
    "validate_missing_values",
}


def _config(name: str, module: str):
    return python_module_server(name, module, cwd=str(REPO_ROOT), env=dict(os.environ))


def _dc_config():
    return _config("data-cleaner", "src.servers.data_cleaner.server")


def _fe_config():
    return _config("feature-engineer", "src.servers.feature_engineer.server")


def _sample_df() -> pd.DataFrame:
    # linha 0 == linha 1 (duplicata); 'age' com nulo; 'city' categórica
    return pd.DataFrame(
        {"age": [20.0, 20.0, None, 40.0], "city": ["sp", "sp", "rj", "mg"]}
    )


def _imported_modules(module) -> set[str]:
    tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
    return names


async def _approve_runs():
    workdir = Path(tempfile.mkdtemp())
    csv = workdir / "in.csv"
    _sample_df().to_csv(csv, index=False)
    store = SqliteStateStore(workdir / "checkpoints.sqlite")
    async with (
        MCPToolClient(_dc_config()) as dc,
        MCPToolClient(_fe_config()) as fe,
    ):
        first = await run_orchestrator(
            dc, str(csv), str(workdir / "out1"), fe_client=fe,
            human_decision="approve", thread_id="run-1", state_store=store,
        )
        second = await run_orchestrator(
            dc, str(csv), str(workdir / "out2"), fe_client=fe,
            human_decision="approve", thread_id="run-2",
        )
    return {"first": first, "second": second, "store": store, "input": csv}


async def _reject_run():
    workdir = Path(tempfile.mkdtemp())
    csv = workdir / "in.csv"
    _sample_df().to_csv(csv, index=False)
    async with MCPToolClient(_dc_config()) as dc:
        return await run_orchestrator(
            dc, str(csv), str(workdir / "out"), human_decision="reject",
            thread_id="rej",
        )


async def _error_run():
    workdir = Path(tempfile.mkdtemp())
    missing = workdir / "does_not_exist.csv"  # nunca criado
    async with MCPToolClient(_dc_config()) as dc:
        return await run_orchestrator(
            dc, str(missing), str(workdir / "out"), thread_id="err",
        )


@pytest.fixture(scope="module")
def approve_runs():
    return asyncio.run(_approve_runs())


@pytest.fixture(scope="module")
def reject_result():
    return asyncio.run(_reject_run())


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
    # após rejeição, etapas de Feature Engineer não executam
    assert "normalize_numeric_columns" not in reject_result["operations"]
    assert "encode_categorical_columns" not in reject_result["operations"]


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
