import asyncio
import json

import pandas as pd
import pytest
from mcp.server.fastmcp.exceptions import ToolError

from src.servers.data_cleaner import tools
from src.servers.data_cleaner.server import SERVER_NAME, create_server

EXPECTED_TOOLS = {
    "profile_dataset",
    "remove_duplicates",
    "impute_missing_values",
    "validate_missing_values",
}

# Parâmetros obrigatórios de cada ferramenta (contrato de entrada).
EXPECTED_REQUIRED = {
    "profile_dataset": {"input_path"},
    "remove_duplicates": {"input_path", "output_path"},
    "impute_missing_values": {"input_path", "output_path"},
    "validate_missing_values": {"input_path"},
}


@pytest.fixture
def server():
    return create_server()


def _make_csv(path, df: pd.DataFrame):
    df.to_csv(path, index=False)
    return path


def _list_tools(server):
    return asyncio.run(server.list_tools())


def _call(server, name, arguments):
    """Chama uma ferramenta MCP e devolve (content_blocks, structured_report)."""
    return asyncio.run(server.call_tool(name, arguments))


def _without_timestamp(report: dict) -> dict:
    return {key: value for key, value in report.items() if key != "timestamp"}


# ------------------------------------------------------------------ exposição


def test_server_name_and_exposed_tools(server):
    assert SERVER_NAME == "data_cleaner"
    names = {tool.name for tool in _list_tools(server)}
    assert names == EXPECTED_TOOLS


def test_tool_input_schemas_match_required_params(server):
    by_name = {tool.name: tool for tool in _list_tools(server)}
    for name, required in EXPECTED_REQUIRED.items():
        schema = by_name[name].inputSchema
        assert set(schema["required"]) == required
        # parâmetros opcionais continuam expostos como propriedades
        assert required.issubset(set(schema["properties"]))


# ------------------------------------------------ contrato idêntico à função pura


def test_profile_matches_pure_function_contract(server, tmp_path):
    df = pd.DataFrame({"a": [1, 2, 2, None], "b": ["x", "y", "y", "z"]})
    csv = _make_csv(tmp_path / "in.csv", df)

    content, structured = _call(server, "profile_dataset", {"input_path": str(csv)})

    # a saída MCP é JSON e idêntica ao texto serializado
    assert structured == json.loads(content[0].text)
    # mesmo contrato de saída da função pura (exceto o timestamp)
    pure = tools.profile_dataset(str(csv))
    assert _without_timestamp(structured) == _without_timestamp(pure)
    assert structured["details"]["n_duplicates"] == 1


def test_validate_matches_pure_function_contract(server, tmp_path):
    df = pd.DataFrame({"a": [1.0, None, None, 4.0]})
    csv = _make_csv(tmp_path / "in.csv", df)

    _, structured = _call(server, "validate_missing_values", {"input_path": str(csv)})

    pure = tools.validate_missing_values(str(csv))
    assert _without_timestamp(structured) == _without_timestamp(pure)
    assert structured["details"]["missing_counts"]["a"] == 2
    assert structured["details"]["missing_fraction"]["a"] == 0.5
    assert structured["status"] == "failed"


# ----------------------------------------------------- happy-path via MCP


def test_remove_duplicates_via_mcp_writes_and_counts(server, tmp_path):
    csv = _make_csv(tmp_path / "in.csv", pd.DataFrame({"a": [1, 1, 2]}))
    out = tmp_path / "out.csv"
    args = {"input_path": str(csv), "output_path": str(out)}

    _, structured = _call(server, "remove_duplicates", args)

    assert out.is_file()
    assert structured["operation"] == "remove_duplicates"
    assert structured["details"]["rows_before"] == 3
    assert structured["details"]["rows_after"] == 2


@pytest.mark.parametrize("strategy", ["mean", "median", "mode", "constant"])
def test_impute_via_mcp_supports_strategies(server, tmp_path, strategy):
    csv = _make_csv(tmp_path / "in.csv", pd.DataFrame({"a": [1.0, 2.0, 3.0, None]}))
    out = tmp_path / "out.csv"
    args = {"input_path": str(csv), "output_path": str(out), "strategy": strategy}
    if strategy == "constant":
        args["fill_value"] = 0.0

    _, structured = _call(server, "impute_missing_values", args)

    assert structured["metrics_after"]["missing_values"]["a"] == 0
    assert pd.read_csv(out)["a"].isna().sum() == 0


# ----------------------------------------------------- propagação de erro


def test_same_input_output_raises_through_mcp(server, tmp_path):
    csv = _make_csv(tmp_path / "in.csv", pd.DataFrame({"a": [1, 1]}))
    args = {"input_path": str(csv), "output_path": str(csv)}

    with pytest.raises(ToolError, match="sobrescrever o dataset de entrada"):
        _call(server, "remove_duplicates", args)
