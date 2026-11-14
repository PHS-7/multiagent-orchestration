"""Lógica de engenharia de variáveis do Feature Engineer (sem camada MCP).

Cada ferramenta:
- lê o dataset via :mod:`src.common.dataset_io`;
- nunca sobrescreve o arquivo de entrada (guardado por ``write_csv``);
- retorna um relatório auditável (dict serializável em JSON, compatível com
  :class:`src.common.schemas.OperationReport`) via :mod:`src.common.audit`.

Disciplina de ML (regra do projeto: "ajustar no treino, aplicar no teste"):
``normalize_numeric_columns`` e ``encode_categorical_columns`` seguem o padrão
*fit/apply*. Sem ``params``/``categories``, os parâmetros são ajustados sobre o
dataset recebido (treino); fornecendo-os, os mesmos parâmetros são aplicados a
outro dataset (teste) sem reajuste. Os parâmetros efetivos são sempre gravados
no relatório, tornando a transformação auditável e reprodutível.

A camada MCP que expõe estas funções como ferramentas será adicionada numa
fatia posterior.
"""

from pathlib import Path
from typing import Any

import pandas as pd
from pandas.api.types import is_numeric_dtype

from src.common.audit import build_operation_report
from src.common.dataset_io import column_profile, read_csv, summarize_dataframe, write_csv
from src.common.schemas import ValidationErrorReport

_NORM_METHODS = ("minmax", "zscore")


def profile_features(input_path: str | Path) -> dict[str, Any]:
    """Perfila as variáveis de um dataset sem modificá-lo.

    Classifica colunas em numéricas e categóricas e coleta estatísticas
    básicas (min/max/média/desvio para numéricas; cardinalidade e valor mais
    frequente para categóricas), além do resumo estrutural padrão.
    """
    df = read_csv(input_path)
    summary = summarize_dataframe(df)
    numeric_columns = _numeric_columns(df)
    categorical_columns = _categorical_columns(df)
    details = {
        **summary,
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "numeric_stats": _numeric_stats(df, numeric_columns),
        "categorical_stats": _categorical_stats(df, categorical_columns),
        "column_profile": column_profile(df),
    }
    return build_operation_report(
        "profile_features",
        input_path=str(input_path),
        details=details,
    )


def normalize_numeric_columns(
    input_path: str | Path,
    output_path: str | Path,
    *,
    method: str = "minmax",
    columns: list[str] | None = None,
    params: dict[str, dict[str, float]] | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Normaliza colunas numéricas (``minmax`` ou ``zscore``) num novo arquivo.

    Sem ``params``, ajusta os parâmetros sobre o dataset recebido; com
    ``params`` (vindos de um treino), aplica-os sem reajuste. Os parâmetros
    efetivos são registrados em ``details.params``. Recusa ``output_path``
    igual ao ``input_path``, preservando o dataset original.
    """
    if method not in _NORM_METHODS:
        raise ValueError(f"Método inválido: {method!r}. Use um de {_NORM_METHODS}.")
    df = read_csv(input_path)
    fitted = params is None
    if fitted:
        params = _fit_normalize_params(df, _select_numeric_columns(df, columns), method)
    _ensure_columns_exist(df, list(params))

    before = summarize_dataframe(df)
    normalized = _apply_normalize(df, params, method)
    after = summarize_dataframe(normalized)
    write_csv(normalized, output_path, input_path=input_path, overwrite=overwrite)

    details = {
        "method": method,
        "columns": list(params),
        "params": params,
        "fitted": fitted,
    }
    return build_operation_report(
        "normalize_numeric_columns",
        input_path=str(input_path),
        output_path=str(output_path),
        metrics_before=before,
        metrics_after=after,
        details=details,
    )


def encode_categorical_columns(
    input_path: str | Path,
    output_path: str | Path,
    *,
    columns: list[str] | None = None,
    categories: dict[str, list[Any]] | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Aplica One-Hot Encoding às colunas categóricas num novo arquivo.

    Sem ``categories``, ajusta as categorias a partir do dataset recebido; com
    ``categories`` (vindas de um treino), gera exatamente as mesmas colunas
    indicadoras — valores não vistos no teste viram linha toda-zero —
    garantindo consistência treino/teste. As categorias efetivas vão para
    ``details.categories``. Recusa ``output_path`` igual ao ``input_path``.
    """
    df = read_csv(input_path)
    fitted = categories is None
    if fitted:
        categories = _fit_categories(df, _select_categorical_columns(df, columns))
    _ensure_columns_exist(df, list(categories))

    before = summarize_dataframe(df)
    encoded = _apply_one_hot(df, categories)
    after = summarize_dataframe(encoded)
    write_csv(encoded, output_path, input_path=input_path, overwrite=overwrite)

    details = {
        "encoded_columns": list(categories),
        "categories": categories,
        "fitted": fitted,
        "output_columns": after["columns"],
    }
    return build_operation_report(
        "encode_categorical_columns",
        input_path=str(input_path),
        output_path=str(output_path),
        metrics_before=before,
        metrics_after=after,
        details=details,
    )


def validate_schema(
    input_path: str | Path,
    *,
    expected_columns: list[str] | None = None,
    expected_dtypes: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Valida o schema de um dataset (sem modificá-lo).

    Verifica colunas esperadas/ausentes e tipos por coluna. ``expected_dtypes``
    usa strings de dtype do pandas (ex.: ``"int64"``, ``"float64"``, ``"str"``)
    e é comparado exatamente. Retorna ``status="failed"`` com uma
    :class:`ValidationErrorReport` por violação (coluna ausente ou tipo
    divergente).
    """
    df = read_csv(input_path)
    present = list(df.columns)
    dtypes = {col: str(df[col].dtype) for col in df.columns}
    missing, violations = _evaluate_schema(
        present, dtypes, expected_columns, expected_dtypes
    )
    details = {
        "columns": present,
        "dtypes": dtypes,
        "expected_columns": expected_columns,
        "expected_dtypes": expected_dtypes,
        "missing_columns": missing,
        "violations": violations,
    }
    return build_operation_report(
        "validate_schema",
        input_path=str(input_path),
        status="failed" if violations else "success",
        details=details,
    )


# --------------------------------------------------------------------------- #
# Auxiliares privados
# --------------------------------------------------------------------------- #


def _to_native(value: Any) -> Any:
    """Converte escalares numpy/pandas para tipos nativos serializáveis."""
    item = getattr(value, "item", None)
    return item() if callable(item) else value


def _ensure_columns_exist(df: pd.DataFrame, columns: list[str]) -> None:
    """Levanta ``ValueError`` se alguma coluna pedida não existir no dataset."""
    missing = [col for col in columns if col not in df.columns]
    if missing:
        raise ValueError(f"Colunas inexistentes no dataset: {missing}")


def _numeric_columns(df: pd.DataFrame) -> list[str]:
    """Nomes das colunas numéricas do dataset."""
    return [col for col in df.columns if is_numeric_dtype(df[col])]


def _categorical_columns(df: pd.DataFrame) -> list[str]:
    """Nomes das colunas não numéricas (categóricas) do dataset."""
    return [col for col in df.columns if not is_numeric_dtype(df[col])]


def _select_numeric_columns(df: pd.DataFrame, columns: list[str] | None) -> list[str]:
    """Colunas numéricas a normalizar; valida existência e tipo se explícitas."""
    if columns is None:
        return _numeric_columns(df)
    _ensure_columns_exist(df, columns)
    non_numeric = [col for col in columns if not is_numeric_dtype(df[col])]
    if non_numeric:
        raise ValueError(f"Colunas não numéricas não podem ser normalizadas: {non_numeric}")
    return list(columns)


def _select_categorical_columns(
    df: pd.DataFrame, columns: list[str] | None
) -> list[str]:
    """Colunas categóricas a codificar; sem seleção, usa as não numéricas."""
    if columns is None:
        return _categorical_columns(df)
    _ensure_columns_exist(df, columns)
    return list(columns)


def _fit_normalize_params(
    df: pd.DataFrame, columns: list[str], method: str
) -> dict[str, dict[str, float]]:
    """Ajusta os parâmetros de normalização por coluna."""
    if method == "minmax":
        return {
            col: {"min": float(df[col].min()), "max": float(df[col].max())}
            for col in columns
        }
    return {
        col: {"mean": float(df[col].mean()), "std": float(df[col].std(ddof=0))}
        for col in columns
    }


def _scale_series(series: pd.Series, params: dict[str, float], method: str) -> pd.Series:
    """Aplica a normalização a uma coluna; colunas constantes viram 0.0."""
    if method == "minmax":
        spread = params["max"] - params["min"]
        return (series - params["min"]) / spread if spread else series * 0.0
    spread = params["std"]
    return (series - params["mean"]) / spread if spread else series * 0.0


def _apply_normalize(
    df: pd.DataFrame, params: dict[str, dict[str, float]], method: str
) -> pd.DataFrame:
    """Aplica os parâmetros de normalização, sem mutar o ``df`` original."""
    result = df.copy()
    for col, col_params in params.items():
        result[col] = _scale_series(result[col], col_params, method)
    return result


def _fit_categories(df: pd.DataFrame, columns: list[str]) -> dict[str, list[Any]]:
    """Categorias (ordenadas) observadas por coluna."""
    return {col: sorted(df[col].dropna().unique().tolist()) for col in columns}


def _apply_one_hot(df: pd.DataFrame, categories: dict[str, list[Any]]) -> pd.DataFrame:
    """One-hot por coluna usando categorias fixas (consistência treino/teste)."""
    result = df.drop(columns=list(categories))
    pieces = [result]
    for col, cats in categories.items():
        values = df[col].astype("object").where(df[col].isin(cats))
        encoded = pd.get_dummies(pd.Categorical(values, categories=cats), prefix=col)
        encoded = encoded.astype("int64")
        encoded.index = df.index
        pieces.append(encoded)
    return pd.concat(pieces, axis=1)


def _numeric_stats(df: pd.DataFrame, columns: list[str]) -> dict[str, dict[str, float]]:
    """Estatísticas descritivas por coluna numérica."""
    return {
        col: {
            "min": float(df[col].min()),
            "max": float(df[col].max()),
            "mean": float(df[col].mean()),
            "std": float(df[col].std(ddof=0)),
        }
        for col in columns
    }


def _categorical_stats(
    df: pd.DataFrame, columns: list[str]
) -> dict[str, dict[str, Any]]:
    """Cardinalidade e valor mais frequente por coluna categórica."""
    stats: dict[str, dict[str, Any]] = {}
    for col in columns:
        counts = df[col].value_counts(dropna=True)
        stats[col] = {
            "n_unique": int(df[col].nunique(dropna=True)),
            "top": None if counts.empty else _to_native(counts.index[0]),
        }
    return stats


def _schema_error(
    field: str, error_type: str, message: str, value: Any
) -> dict[str, Any]:
    """Constrói uma violação de schema serializável."""
    return ValidationErrorReport(
        field=field, message=message, error_type=error_type, value=value
    ).model_dump()


def _missing_column_violations(missing: list[str]) -> list[dict[str, Any]]:
    """Violações para colunas esperadas e ausentes."""
    return [
        _schema_error(col, "missing_column", f"Coluna esperada ausente: {col}", None)
        for col in missing
    ]


def _dtype_violations(
    expected_dtypes: dict[str, str], dtypes: dict[str, str], present: list[str]
) -> list[dict[str, Any]]:
    """Violações para colunas presentes cujo tipo difere do esperado."""
    return [
        _schema_error(
            col,
            "dtype_mismatch",
            f"Tipo esperado {exp!r}, encontrado {dtypes[col]!r}",
            dtypes[col],
        )
        for col, exp in expected_dtypes.items()
        if col in present and dtypes[col] != exp
    ]


def _evaluate_schema(
    present: list[str],
    dtypes: dict[str, str],
    expected_columns: list[str] | None,
    expected_dtypes: dict[str, str] | None,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Calcula (colunas ausentes, violações) a partir do schema esperado."""
    exp_cols = list(expected_columns or [])
    exp_dtypes = expected_dtypes or {}
    expected_present = list(dict.fromkeys(exp_cols + list(exp_dtypes)))
    missing = [col for col in expected_present if col not in present]
    violations = _missing_column_violations(missing) + _dtype_violations(
        exp_dtypes, dtypes, present
    )
    return missing, violations
