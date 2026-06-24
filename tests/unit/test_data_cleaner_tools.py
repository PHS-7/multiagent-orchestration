import json

import pandas as pd
import pytest

from src.common.schemas import OperationReport
from src.servers.data_cleaner.tools import (
    impute_missing_values,
    profile_dataset,
    remove_duplicates,
    validate_missing_values,
)


def _make_csv(path, df: pd.DataFrame):
    df.to_csv(path, index=False)
    return path


# --------------------------------------------------------------- profile_dataset


def test_profile_dataset_reports_rows_cols_types_nulls_duplicates(tmp_path):
    df = pd.DataFrame({"a": [1, 2, 2, None], "b": ["x", "y", "y", "z"]})
    src = _make_csv(tmp_path / "in.csv", df)

    report = profile_dataset(src)
    details = report["details"]

    assert details["n_rows"] == 4
    assert details["n_columns"] == 2
    assert set(details["dtypes"]) == {"a", "b"}
    assert details["missing_values"]["a"] == 1
    assert details["missing_values"]["b"] == 0
    assert details["missing_fraction"]["a"] == 0.25
    assert details["n_duplicates"] == 1  # linha (2, 'y') repetida
    OperationReport.model_validate(report)
    json.dumps(report)  # relatório precisa ser de fato serializável em JSON


# ------------------------------------------------------------- remove_duplicates


def test_remove_duplicates_writes_new_file_and_counts(tmp_path):
    df = pd.DataFrame({"a": [1, 1, 2], "b": ["x", "x", "y"]})
    src = _make_csv(tmp_path / "in.csv", df)
    out = tmp_path / "out" / "dedup.csv"

    report = remove_duplicates(src, out)
    details = report["details"]

    assert out.is_file()
    assert details["rows_before"] == 3
    assert details["rows_after"] == 2
    assert details["duplicates_removed"] == 1
    assert len(pd.read_csv(out)) == 2
    # o dataset original permanece intacto (3 linhas)
    assert len(pd.read_csv(src)) == 3
    OperationReport.model_validate(report)
    json.dumps(report)


def test_remove_duplicates_refuses_same_input_output(tmp_path):
    src = _make_csv(tmp_path / "in.csv", pd.DataFrame({"a": [1, 1]}))
    with pytest.raises(ValueError, match="sobrescrever o dataset de entrada"):
        remove_duplicates(src, src)


# ----------------------------------------------------------- impute_missing_values


@pytest.mark.parametrize("strategy", ["mean", "median", "mode", "constant"])
def test_impute_supports_all_required_strategies(tmp_path, strategy):
    src = _make_csv(tmp_path / "in.csv", pd.DataFrame({"a": [1.0, 2.0, 3.0, None]}))
    out = tmp_path / "out.csv"
    kwargs = {"fill_value": 0.0} if strategy == "constant" else {}

    report = impute_missing_values(src, out, strategy=strategy, **kwargs)

    assert pd.read_csv(out)["a"].isna().sum() == 0
    assert report["metrics_after"]["missing_values"]["a"] == 0
    assert "a" in report["details"]["fill_values"]
    OperationReport.model_validate(report)
    json.dumps(report)


def test_impute_mean_value_and_count_are_correct(tmp_path):
    src = _make_csv(tmp_path / "in.csv", pd.DataFrame({"a": [1.0, 2.0, 3.0, None]}))
    out = tmp_path / "out.csv"

    report = impute_missing_values(src, out, strategy="mean")

    assert report["details"]["fill_values"]["a"] == 2.0  # média de 1, 2, 3
    assert report["details"]["imputed_counts"]["a"] == 1
    # input original permanece com o nulo
    assert pd.read_csv(src)["a"].isna().sum() == 1


def test_impute_mean_records_skipped_non_numeric_columns(tmp_path):
    df = pd.DataFrame({"num": [1.0, None, 3.0], "txt": ["a", None, "c"]})
    src = _make_csv(tmp_path / "in.csv", df)
    out = tmp_path / "out.csv"

    report = impute_missing_values(src, out, strategy="mean")
    details = report["details"]

    # coluna numérica é imputada; a textual é registrada como ignorada
    assert "num" in details["fill_values"]
    assert details["skipped_columns"] == ["txt"]
    assert pd.read_csv(out)["txt"].isna().sum() == 1  # txt não foi imputada
    json.dumps(report)


def test_impute_constant_requires_fill_value(tmp_path):
    src = _make_csv(tmp_path / "in.csv", pd.DataFrame({"a": [1.0, None]}))
    with pytest.raises(ValueError):
        impute_missing_values(src, tmp_path / "out.csv", strategy="constant")


def test_impute_rejects_unknown_strategy(tmp_path):
    src = _make_csv(tmp_path / "in.csv", pd.DataFrame({"a": [1.0, None]}))
    with pytest.raises(ValueError):
        impute_missing_values(src, tmp_path / "out.csv", strategy="bogus")


def test_impute_rejects_nonexistent_column(tmp_path):
    src = _make_csv(tmp_path / "in.csv", pd.DataFrame({"a": [1.0, None]}))
    with pytest.raises(ValueError):
        impute_missing_values(src, tmp_path / "out.csv", columns=["nope"])


def test_impute_refuses_same_input_output(tmp_path):
    src = _make_csv(tmp_path / "in.csv", pd.DataFrame({"a": [1.0, None]}))
    with pytest.raises(ValueError, match="sobrescrever o dataset de entrada"):
        impute_missing_values(src, src, strategy="mean")


# --------------------------------------------------------- validate_missing_values


def test_validate_returns_counts_and_fractions(tmp_path):
    df = pd.DataFrame({"a": [1.0, None, None, 4.0], "b": [1, 2, 3, 4]})
    src = _make_csv(tmp_path / "in.csv", df)

    report = validate_missing_values(src)
    details = report["details"]

    assert details["missing_counts"]["a"] == 2
    assert details["missing_counts"]["b"] == 0
    assert details["missing_fraction"]["a"] == 0.5
    assert details["missing_fraction"]["b"] == 0.0
    OperationReport.model_validate(report)
    json.dumps(report)


def test_validate_fails_on_missing_by_default(tmp_path):
    src = _make_csv(tmp_path / "in.csv", pd.DataFrame({"a": [1.0, None]}))

    report = validate_missing_values(src)

    assert report["status"] == "failed"
    assert len(report["details"]["violations"]) == 1
    assert report["details"]["violations"][0]["field"] == "a"


def test_validate_succeeds_when_no_missing(tmp_path):
    df = pd.DataFrame({"a": [1.0, 2.0], "b": ["x", "y"]})
    src = _make_csv(tmp_path / "in.csv", df)

    report = validate_missing_values(src)

    assert report["status"] == "success"
    assert report["details"]["violations"] == []


def test_validate_respects_max_missing_fraction(tmp_path):
    src = _make_csv(tmp_path / "in.csv", pd.DataFrame({"a": [1.0, None, 3.0, 4.0]}))

    tolerant = validate_missing_values(src, max_missing_fraction=0.5)
    strict = validate_missing_values(src, max_missing_fraction=0.1)

    assert tolerant["status"] == "success"  # 0.25 <= 0.5
    assert strict["status"] == "failed"  # 0.25 > 0.1


def test_validate_flags_missing_required_column(tmp_path):
    src = _make_csv(tmp_path / "in.csv", pd.DataFrame({"a": [1.0, 2.0]}))

    report = validate_missing_values(src, required_columns=["a", "nonexistent"])

    assert report["status"] == "failed"
    error_types = {v["error_type"] for v in report["details"]["violations"]}
    assert "missing_column" in error_types
