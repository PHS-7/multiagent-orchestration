import ast
import json
from pathlib import Path

import pandas as pd
import pytest

from src.baseline import hardcoded_tools, stateless_pipeline
from src.baseline.stateless_pipeline import run_stateless_baseline
from src.common.schemas import OperationReport
from src.servers.data_cleaner import tools as data_cleaner_tools
from src.servers.feature_engineer import tools as feature_engineer_tools

EXPECTED_OPERATIONS = [
    "profile_dataset",
    "remove_duplicates",
    "impute_missing_values",
    "validate_missing_values",
    "normalize_numeric_columns",
    "encode_categorical_columns",
    "validate_schema",
]


def _sample_df() -> pd.DataFrame:
    # linha 0 == linha 1 (duplicata); 'age' tem um nulo; 'city' é categórica
    return pd.DataFrame(
        {
            "age": [20.0, 20.0, None, 40.0],
            "city": ["sp", "sp", "rj", "mg"],
        }
    )


def _make_csv(path, df: pd.DataFrame):
    df.to_csv(path, index=False)
    return path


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


# 1. fluxo completo num CSV temporário
def test_baseline_runs_full_flow(tmp_path):
    src = _make_csv(tmp_path / "in.csv", _sample_df())
    out_dir = tmp_path / "out"

    report = run_stateless_baseline(src, out_dir, expected_columns=["age"])

    assert report["operation"] == "stateless_baseline_pipeline"
    assert report["details"]["operations"] == EXPECTED_OPERATIONS
    # remove_duplicates retirou exatamente 1 linha duplicada
    dedup_report = report["details"]["step_reports"][1]
    assert dedup_report["operation"] == "remove_duplicates"
    assert dedup_report["details"]["duplicates_removed"] == 1
    OperationReport.model_validate(report)
    json.dumps(report)  # relatório agregado precisa ser serializável


# 2. arquivo original não é sobrescrito
def test_baseline_does_not_overwrite_input(tmp_path):
    original = _sample_df()
    src = _make_csv(tmp_path / "in.csv", original)

    run_stateless_baseline(src, tmp_path / "out", expected_columns=["age"])

    reloaded = pd.read_csv(src)
    assert len(reloaded) == 4
    assert reloaded["age"].isna().sum() == 1
    assert reloaded["city"].tolist() == ["sp", "sp", "rj", "mg"]


# 3. relatório final contém a lista de operações executadas
def test_baseline_report_lists_operations(tmp_path):
    src = _make_csv(tmp_path / "in.csv", _sample_df())

    report = run_stateless_baseline(src, tmp_path / "out")

    # sem expected_columns/dtypes, validate_schema não roda
    assert report["details"]["operations"] == EXPECTED_OPERATIONS[:-1]
    assert "validate_schema" not in report["details"]["operations"]


# 4. acoplamento direto: o registro guarda as próprias funções puras
def test_baseline_couples_directly_to_tool_functions():
    assert (
        hardcoded_tools.TOOLS["profile_dataset"]
        is data_cleaner_tools.profile_dataset
    )
    assert (
        hardcoded_tools.TOOLS["normalize_numeric_columns"]
        is feature_engineer_tools.normalize_numeric_columns
    )


# 5. coluna inválida gera erro controlado (ValueError)
def test_baseline_invalid_column_raises_controlled_error(tmp_path):
    src = _make_csv(tmp_path / "in.csv", _sample_df())

    with pytest.raises(ValueError, match="inexistentes"):
        run_stateless_baseline(
            src, tmp_path / "out", normalize_columns=["nonexistent"]
        )


# 6. pipeline gera um arquivo final de saída
def test_baseline_produces_final_output_file(tmp_path):
    src = _make_csv(tmp_path / "in.csv", _sample_df())
    out_dir = tmp_path / "out"

    report = run_stateless_baseline(src, out_dir)

    final = Path(report["output_path"])
    assert final.is_file()
    assert final.parent == out_dir
    assert (out_dir / "baseline_report.json").is_file()


# 7. baseline não depende de MCP nem de LangGraph
def test_baseline_does_not_depend_on_mcp_or_langgraph():
    for module in (stateless_pipeline, hardcoded_tools):
        modules = _imported_modules(module)
        assert not any("mcp" in name or "langgraph" in name for name in modules)
    assert run_stateless_baseline.__module__.startswith("src.baseline")
