import asyncio
import json

import pandas as pd
import pytest
from mcp.server.fastmcp.exceptions import ToolError

from src.servers.feature_engineer import tools
from src.servers.feature_engineer.server import SERVER_NAME, create_server

EXPECTED_TOOLS = {
    "profile_features",
    "normalize_numeric_columns",
    "encode_categorical_columns",
    "validate_schema",
}

# Parâmetros obrigatórios de cada ferramenta (contrato de entrada).
EXPECTED_REQUIRED = {
    "profile_features": {"input_path"},
    "normalize_numeric_columns": {"input_path", "output_path"},
    "encode_categorical_columns": {"input_path", "output_path"},
    "validate_schema": {"input_path"},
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
    assert SERVER_NAME == "feature_engineer"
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
    df = pd.DataFrame({"age": [10, 20, 30], "city": ["sp", "rj", "sp"]})
    csv = _make_csv(tmp_path / "in.csv", df)

    content, structured = _call(server, "profile_features", {"input_path": str(csv)})

    # a saída MCP é JSON e idêntica ao texto serializado
    assert structured == json.loads(content[0].text)
    # mesmo contrato de saída da função pura (exceto o timestamp)
    pure = tools.profile_features(str(csv))
    assert _without_timestamp(structured) == _without_timestamp(pure)
    assert structured["details"]["numeric_columns"] == ["age"]


def test_validate_schema_matches_pure_function_contract(server, tmp_path):
    df = pd.DataFrame({"age": [1, 2], "city": ["a", "b"]})
    csv = _make_csv(tmp_path / "in.csv", df)
    args = {
        "input_path": str(csv),
        "expected_columns": ["age", "city", "income"],
        "expected_dtypes": {"age": "int64"},
    }

    _, structured = _call(server, "validate_schema", args)

    pure = tools.validate_schema(
        str(csv), expected_columns=["age", "city", "income"], expected_dtypes={"age": "int64"}
    )
    assert _without_timestamp(structured) == _without_timestamp(pure)
    assert structured["status"] == "failed"
    assert structured["details"]["missing_columns"] == ["income"]


# ----------------------------------------------------- happy-path via MCP


def test_normalize_minmax_via_mcp(server, tmp_path):
    csv = _make_csv(tmp_path / "in.csv", pd.DataFrame({"x": [0.0, 5.0, 10.0]}))
    out = tmp_path / "out.csv"
    args = {"input_path": str(csv), "output_path": str(out), "method": "minmax"}

    _, structured = _call(server, "normalize_numeric_columns", args)

    assert out.is_file()
    assert structured["operation"] == "normalize_numeric_columns"
    assert structured["details"]["params"]["x"] == {"min": 0.0, "max": 10.0}
    assert pd.read_csv(out)["x"].tolist() == [0.0, 0.5, 1.0]


def test_encode_one_hot_via_mcp(server, tmp_path):
    csv = _make_csv(tmp_path / "in.csv", pd.DataFrame({"city": ["sp", "rj", "sp"]}))
    out = tmp_path / "out.csv"
    args = {"input_path": str(csv), "output_path": str(out)}

    _, structured = _call(server, "encode_categorical_columns", args)

    encoded = pd.read_csv(out)
    assert structured["operation"] == "encode_categorical_columns"
    assert structured["details"]["fitted"] is True
    assert set(encoded.columns) == {"city_rj", "city_sp"}


# ----------------------------------------------------- propagação de erro


def test_same_input_output_raises_through_mcp(server, tmp_path):
    csv = _make_csv(tmp_path / "in.csv", pd.DataFrame({"x": [1.0, 2.0]}))
    args = {"input_path": str(csv), "output_path": str(csv), "method": "minmax"}

    with pytest.raises(ToolError, match="sobrescrever o dataset de entrada"):
        _call(server, "normalize_numeric_columns", args)
