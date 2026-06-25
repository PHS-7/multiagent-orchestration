import ast
import asyncio
import json
import os
import tempfile
from pathlib import Path

import pandas as pd
import pytest

from src.orchestrator import mcp_client
from src.orchestrator.mcp_client import (
    MCPClientError,
    MCPToolClient,
    MCPToolError,
    python_module_server,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def _config(name: str, module: str):
    return python_module_server(name, module, cwd=str(REPO_ROOT), env=dict(os.environ))


def _imported_modules(module) -> set[str]:
    """Nomes de módulos importados estaticamente por ``module`` (via AST)."""
    tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
    return names


async def _capture_tool_error(client, name, arguments):
    try:
        await client.call_tool(name, arguments)
    except MCPToolError as exc:
        return str(exc)
    return None


async def _gather_data_cleaner():
    """Exercita explicitamente connect/list/call/erros/close num só servidor."""
    workdir = tempfile.mkdtemp()
    csv = os.path.join(workdir, "in.csv")
    pd.DataFrame({"a": [1, 1, 2, None]}).to_csv(csv, index=False)

    client = MCPToolClient(_config("data-cleaner", "src.servers.data_cleaner.server"))
    await client.connect()
    tools = await client.list_tools()
    profile = await client.call_tool("profile_dataset", {"input_path": csv})
    unknown_error = await _capture_tool_error(client, "does_not_exist", {})
    bad_params_error = await _capture_tool_error(client, "profile_dataset", {})
    await client.close()

    # após close, qualquer chamada deve falhar de forma controlada
    post_close_error = None
    try:
        await client.list_tools()
    except MCPClientError as exc:
        post_close_error = str(exc)

    return {
        "tools": tools,
        "profile": profile,
        "unknown_error": unknown_error,
        "bad_params_error": bad_params_error,
        "post_close_error": post_close_error,
    }


async def _list_feature_engineer():
    config = _config("feature-engineer", "src.servers.feature_engineer.server")
    async with MCPToolClient(config) as client:  # exercita o context manager
        tools = await client.list_tools()
    return {tool["name"] for tool in tools}


@pytest.fixture(scope="module")
def dc_results():
    return asyncio.run(_gather_data_cleaner())


@pytest.fixture(scope="module")
def fe_tool_names():
    return asyncio.run(_list_feature_engineer())


# 1. inicia conexão com o servidor Data Cleaner
def test_connects_to_data_cleaner(dc_results):
    assert dc_results["tools"], "lista de ferramentas vazia indica falha de conexão"


# 2. list_tools retorna as ferramentas esperadas
def test_lists_expected_data_cleaner_tools(dc_results):
    names = {tool["name"] for tool in dc_results["tools"]}
    assert {
        "profile_dataset",
        "remove_duplicates",
        "impute_missing_values",
        "validate_missing_values",
    } <= names


# 3. chamada válida a profile_dataset retorna relatório serializável
def test_profile_dataset_returns_serializable_report(dc_results):
    report = dc_results["profile"]
    assert report["operation"] == "profile_dataset"
    assert "details" in report
    json.dumps(report)  # precisa ser serializável em JSON


# 4. ferramenta inexistente gera erro controlado
def test_unknown_tool_raises_controlled_error(dc_results):
    assert dc_results["unknown_error"] is not None
    assert "does_not_exist" in dc_results["unknown_error"]


# 4b. parâmetros inválidos geram erro controlado
def test_invalid_params_raise_controlled_error(dc_results):
    assert dc_results["bad_params_error"] is not None
    assert "input_path" in dc_results["bad_params_error"]


# 5. o cliente MCP não importa diretamente os módulos tools.py dos servidores
def test_mcp_client_does_not_import_server_tools():
    modules = _imported_modules(mcp_client)
    assert not any(name.startswith("src.servers") for name in modules)
    assert not any("tools" in name and "servers" in name for name in modules)
    # e prova que a comunicação é pelo SDK MCP (protocolo), não por import direto
    assert any(name == "mcp" or name.startswith("mcp.") for name in modules)


# 6. encerramento da conexão (cliente fica inutilizável após close)
def test_close_makes_client_unusable(dc_results):
    assert dc_results["post_close_error"] is not None
    assert "conectado" in dc_results["post_close_error"]


# 7. listagem das ferramentas do Feature Engineer
def test_lists_feature_engineer_tools(fe_tool_names):
    assert {
        "profile_features",
        "normalize_numeric_columns",
        "encode_categorical_columns",
        "validate_schema",
    } <= fe_tool_names
