import json

import pandas as pd
import pytest

from src.common.schemas import OperationReport
from src.servers.feature_engineer.tools import (
    encode_categorical_columns,
    normalize_numeric_columns,
    profile_features,
    validate_schema,
)


def _make_csv(path, df: pd.DataFrame):
    df.to_csv(path, index=False)
    return path


# --------------------------------------------------------------- profile_features


def test_profile_features_classifies_and_collects_stats(tmp_path):
    df = pd.DataFrame({"age": [10, 20, 30], "city": ["sp", "rj", "sp"]})
    src = _make_csv(tmp_path / "in.csv", df)

    report = profile_features(src)
    details = report["details"]

    assert details["numeric_columns"] == ["age"]
    assert details["categorical_columns"] == ["city"]
    assert details["numeric_stats"]["age"]["min"] == 10.0
    assert details["numeric_stats"]["age"]["max"] == 30.0
    assert details["numeric_stats"]["age"]["mean"] == 20.0
    assert details["categorical_stats"]["city"]["n_unique"] == 2
    assert details["categorical_stats"]["city"]["top"] == "sp"
    OperationReport.model_validate(report)
    json.dumps(report)


# ----------------------------------------------------- normalize_numeric_columns


def test_normalize_minmax_scales_to_unit_range(tmp_path):
    src = _make_csv(tmp_path / "in.csv", pd.DataFrame({"x": [0.0, 5.0, 10.0]}))
    out = tmp_path / "out.csv"

    report = normalize_numeric_columns(src, out, method="minmax")

    assert pd.read_csv(out)["x"].tolist() == [0.0, 0.5, 1.0]
    assert report["details"]["method"] == "minmax"
    assert report["details"]["params"]["x"] == {"min": 0.0, "max": 10.0}
    assert report["details"]["fitted"] is True
    # original intacto
    assert pd.read_csv(src)["x"].tolist() == [0.0, 5.0, 10.0]
    OperationReport.model_validate(report)
    json.dumps(report)


def test_normalize_zscore_uses_population_std(tmp_path):
    src = _make_csv(tmp_path / "in.csv", pd.DataFrame({"x": [1.0, 2.0, 3.0]}))
    out = tmp_path / "out.csv"

    report = normalize_numeric_columns(src, out, method="zscore")

    params = report["details"]["params"]["x"]
    assert params["mean"] == 2.0
    assert params["std"] == pytest.approx(0.816496, rel=1e-4)
    values = pd.read_csv(out)["x"].tolist()
    assert values == pytest.approx([-1.224744, 0.0, 1.224744], rel=1e-4)


def test_normalize_rejects_invalid_method(tmp_path):
    src = _make_csv(tmp_path / "in.csv", pd.DataFrame({"x": [1.0, 2.0]}))
    with pytest.raises(ValueError, match="Método inválido"):
        normalize_numeric_columns(src, tmp_path / "out.csv", method="robust")


def test_normalize_rejects_non_numeric_column(tmp_path):
    df = pd.DataFrame({"x": [1.0, 2.0], "city": ["a", "b"]})
    src = _make_csv(tmp_path / "in.csv", df)
    with pytest.raises(ValueError, match="não numéricas"):
        normalize_numeric_columns(src, tmp_path / "out.csv", columns=["city"])


def test_normalize_refuses_same_input_output(tmp_path):
    src = _make_csv(tmp_path / "in.csv", pd.DataFrame({"x": [1.0, 2.0]}))
    with pytest.raises(ValueError, match="sobrescrever o dataset de entrada"):
        normalize_numeric_columns(src, src, method="minmax")


def test_normalize_applies_injected_train_params_to_test(tmp_path):
    train = _make_csv(tmp_path / "train.csv", pd.DataFrame({"x": [0.0, 10.0]}))
    train_report = normalize_numeric_columns(
        train, tmp_path / "train_out.csv", method="minmax"
    )
    params = train_report["details"]["params"]

    test = _make_csv(tmp_path / "test.csv", pd.DataFrame({"x": [5.0, 20.0]}))
    test_report = normalize_numeric_columns(
        test, tmp_path / "test_out.csv", method="minmax", params=params
    )

    # escala com os parâmetros do TREINO (20 -> 2.0, fora de [0,1]) sem reajuste
    assert pd.read_csv(tmp_path / "test_out.csv")["x"].tolist() == [0.5, 2.0]
    assert test_report["details"]["fitted"] is False
    assert test_report["details"]["params"] == params


# --------------------------------------------------- encode_categorical_columns


def test_encode_one_hot_fits_and_replaces_column(tmp_path):
    df = pd.DataFrame({"city": ["sp", "rj", "sp"], "age": [1, 2, 3]})
    src = _make_csv(tmp_path / "in.csv", df)
    out = tmp_path / "out.csv"

    report = encode_categorical_columns(src, out, columns=["city"])
    encoded = pd.read_csv(out)

    assert "city" not in encoded.columns
    assert set(encoded.columns) == {"age", "city_rj", "city_sp"}
    assert encoded["city_sp"].tolist() == [1, 0, 1]
    assert encoded["city_rj"].tolist() == [0, 1, 0]
    assert report["details"]["categories"]["city"] == ["rj", "sp"]
    assert report["details"]["fitted"] is True
    OperationReport.model_validate(report)
    json.dumps(report)


def test_encode_applies_injected_train_categories_to_test(tmp_path):
    src = _make_csv(tmp_path / "test.csv", pd.DataFrame({"city": ["sp", "xx"]}))
    out = tmp_path / "out.csv"
    train_categories = {"city": ["sp", "rj", "mg"]}

    report = encode_categorical_columns(src, out, categories=train_categories)
    encoded = pd.read_csv(out)

    # colunas seguem as categorias do treino; 'xx' (não visto) vira linha zero
    assert list(encoded.columns) == ["city_sp", "city_rj", "city_mg"]
    assert encoded["city_sp"].tolist() == [1, 0]
    assert encoded["city_rj"].tolist() == [0, 0]
    assert encoded["city_mg"].tolist() == [0, 0]
    assert report["details"]["fitted"] is False


def test_encode_refuses_same_input_output(tmp_path):
    src = _make_csv(tmp_path / "in.csv", pd.DataFrame({"city": ["a", "b"]}))
    with pytest.raises(ValueError, match="sobrescrever o dataset de entrada"):
        encode_categorical_columns(src, src)


# ----------------------------------------------------------------- validate_schema


def test_validate_schema_success(tmp_path):
    df = pd.DataFrame({"age": [1, 2], "city": ["a", "b"]})
    src = _make_csv(tmp_path / "in.csv", df)

    report = validate_schema(
        src, expected_columns=["age", "city"], expected_dtypes={"age": "int64"}
    )

    assert report["status"] == "success"
    assert report["details"]["violations"] == []
    assert report["details"]["columns"] == ["age", "city"]
    assert report["details"]["dtypes"]["age"] == "int64"
    OperationReport.model_validate(report)
    json.dumps(report)


def test_validate_schema_flags_missing_column(tmp_path):
    src = _make_csv(tmp_path / "in.csv", pd.DataFrame({"age": [1, 2]}))

    report = validate_schema(src, expected_columns=["age", "income"])

    assert report["status"] == "failed"
    assert report["details"]["missing_columns"] == ["income"]
    error_types = {v["error_type"] for v in report["details"]["violations"]}
    assert "missing_column" in error_types


def test_validate_schema_flags_dtype_mismatch(tmp_path):
    src = _make_csv(tmp_path / "in.csv", pd.DataFrame({"age": [1, 2]}))

    report = validate_schema(src, expected_dtypes={"age": "float64"})

    assert report["status"] == "failed"
    violations = report["details"]["violations"]
    assert violations[0]["error_type"] == "dtype_mismatch"
    assert violations[0]["field"] == "age"
