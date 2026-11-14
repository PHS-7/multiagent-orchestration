"""Lógica de limpeza de dados do servidor Data Cleaner (sem camada MCP).

Cada ferramenta:
- lê o dataset via :mod:`src.common.dataset_io`;
- nunca sobrescreve o arquivo de entrada (a escrita é guardada por
  ``write_csv``, que recusa ``output_path`` igual ao ``input_path``);
- retorna um relatório auditável (dict serializável em JSON, compatível com
  :class:`src.common.schemas.OperationReport`) construído por
  :mod:`src.common.audit`.

A camada MCP que expõe estas funções como ferramentas será adicionada numa
fatia posterior.
"""

from pathlib import Path
from typing import Any

import pandas as pd

from src.common.audit import build_operation_report
from src.common.dataset_io import column_profile, read_csv, summarize_dataframe, write_csv
from src.common.schemas import ValidationErrorReport

_STRATEGIES = ("mean", "median", "mode", "constant")


def profile_dataset(input_path: str | Path) -> dict[str, Any]:
    """Perfila um dataset sem modificá-lo.

    O relatório inclui número de linhas, colunas, tipos por coluna, contagem e
    proporção de valores nulos e a quantidade de linhas duplicadas.
    """
    df = read_csv(input_path)
    summary = summarize_dataframe(df)
    n_rows = summary["n_rows"]
    missing_fraction = {
        col: (count / n_rows if n_rows else 0.0)
        for col, count in summary["missing_values"].items()
    }
    details = {
        **summary,
        "missing_fraction": missing_fraction,
        "n_duplicates": int(df.duplicated().sum()),
        "column_profile": column_profile(df),
    }
    return build_operation_report(
        "profile_dataset",
        input_path=str(input_path),
        details=details,
    )


def remove_duplicates(
    input_path: str | Path,
    output_path: str | Path,
    *,
    subset: list[str] | None = None,
    keep: str = "first",
    overwrite: bool = False,
) -> dict[str, Any]:
    """Remove linhas duplicadas e salva o resultado num novo arquivo.

    Registra a contagem de linhas antes e depois. Recusa ``output_path`` igual
    ao ``input_path`` (via ``write_csv``), preservando o dataset original.
    """
    df = read_csv(input_path)
    before = summarize_dataframe(df)
    deduped = df.drop_duplicates(subset=subset, keep=keep)
    after = summarize_dataframe(deduped)
    write_csv(deduped, output_path, input_path=input_path, overwrite=overwrite)

    details = {
        "rows_before": before["n_rows"],
        "rows_after": after["n_rows"],
        "duplicates_removed": before["n_rows"] - after["n_rows"],
        "subset": list(subset) if subset is not None else None,
        "keep": keep,
    }
    return build_operation_report(
        "remove_duplicates",
        input_path=str(input_path),
        output_path=str(output_path),
        metrics_before=before,
        metrics_after=after,
        details=details,
    )


def impute_missing_values(
    input_path: str | Path,
    output_path: str | Path,
    *,
    strategy: str = "mean",
    columns: list[str] | None = None,
    fill_value: Any = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Imputa valores ausentes e salva o resultado num novo arquivo.

    Estratégias suportadas: ``"mean"``, ``"median"``, ``"mode"`` e
    ``"constant"`` (esta exige ``fill_value``). Os valores usados na imputação
    são calculados sobre o dataset recebido e registrados no relatório, o que
    os torna auditáveis e reutilizáveis. Recusa ``output_path`` igual ao
    ``input_path``, preservando o dataset original.
    """
    df = read_csv(input_path)
    target_columns = _resolve_target_columns(df, columns)

    before = summarize_dataframe(df)
    fill_values = _compute_fill_values(df, target_columns, strategy, fill_value)
    imputed = df.fillna(value=fill_values) if fill_values else df.copy()
    after = summarize_dataframe(imputed)
    write_csv(imputed, output_path, input_path=input_path, overwrite=overwrite)

    details = _build_impute_details(strategy, target_columns, fill_values, before, after)
    return build_operation_report(
        "impute_missing_values",
        input_path=str(input_path),
        output_path=str(output_path),
        metrics_before=before,
        metrics_after=after,
        details=details,
    )


def validate_missing_values(
    input_path: str | Path,
    *,
    required_columns: list[str] | None = None,
    max_missing_fraction: float | None = None,
) -> dict[str, Any]:
    """Valida a presença de valores ausentes num dataset (sem modificá-lo).

    Retorna a contagem e a proporção de nulos por coluna. Por padrão a
    tolerância é zero: qualquer coluna com nulos gera uma violação e
    ``status="failed"``. ``max_missing_fraction`` afrouxa o limite e
    ``required_columns`` restringe a checagem (e exige a presença das colunas).
    """
    df = read_csv(input_path)
    n_rows, counts, fractions = _missing_stats(df)
    threshold = max_missing_fraction if max_missing_fraction is not None else 0.0

    violations = _collect_missing_violations(
        existing_columns=list(df.columns),
        fractions=fractions,
        threshold=threshold,
        required_columns=required_columns,
    )
    details = {
        "n_rows": n_rows,
        "missing_counts": counts,
        "missing_fraction": fractions,
        "threshold": threshold,
        "violations": violations,
    }
    return build_operation_report(
        "validate_missing_values",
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


def _resolve_target_columns(
    df: pd.DataFrame, columns: list[str] | None
) -> list[str]:
    """Valida as colunas pedidas; sem seleção, usa todas as colunas."""
    if columns is None:
        return list(df.columns)
    missing = [col for col in columns if col not in df.columns]
    if missing:
        raise ValueError(f"Colunas inexistentes no dataset: {missing}")
    return list(columns)


def _stat_fill(df: pd.DataFrame, columns: list[str], strategy: str) -> dict[str, Any]:
    """Valores de imputação para mean/median, restrito a colunas numéricas."""
    numeric_cols = set(df.select_dtypes(include="number").columns)
    targets = [col for col in columns if col in numeric_cols]
    agg = df[targets].mean() if strategy == "mean" else df[targets].median()
    return {col: float(agg[col]) for col in targets}


def _mode_fill(df: pd.DataFrame, columns: list[str]) -> dict[str, Any]:
    """Valores de imputação pela moda (primeira moda de cada coluna)."""
    fills: dict[str, Any] = {}
    for col in columns:
        modes = df[col].mode(dropna=True)
        if not modes.empty:
            fills[col] = _to_native(modes.iloc[0])
    return fills


def _constant_fill(columns: list[str], fill_value: Any) -> dict[str, Any]:
    """Valores de imputação para a estratégia constante."""
    if fill_value is None:
        raise ValueError("strategy='constant' exige um fill_value não nulo.")
    return {col: fill_value for col in columns}


def _compute_fill_values(
    df: pd.DataFrame, columns: list[str], strategy: str, fill_value: Any
) -> dict[str, Any]:
    """Calcula o dicionário coluna -> valor de preenchimento por estratégia."""
    if strategy == "constant":
        return _constant_fill(columns, fill_value)
    if strategy == "mode":
        return _mode_fill(df, columns)
    if strategy in ("mean", "median"):
        return _stat_fill(df, columns, strategy)
    raise ValueError(
        f"Estratégia de imputação inválida: {strategy!r}. Use uma de {_STRATEGIES}."
    )


def _imputed_counts(
    fill_values: dict[str, Any], before: dict[str, Any], after: dict[str, Any]
) -> dict[str, int]:
    """Quantidade de nulos preenchidos por coluna (antes - depois)."""
    return {
        col: before["missing_values"][col] - after["missing_values"][col]
        for col in fill_values
    }


def _build_impute_details(
    strategy: str,
    target_columns: list[str],
    fill_values: dict[str, Any],
    before: dict[str, Any],
    after: dict[str, Any],
) -> dict[str, Any]:
    """Monta o bloco ``details`` do relatório de imputação.

    ``skipped_columns`` lista colunas pedidas que não receberam valor (ex.:
    colunas não numéricas sob mean/median), preservando a auditabilidade.
    """
    counts = _imputed_counts(fill_values, before, after)
    return {
        "strategy": strategy,
        "requested_columns": target_columns,
        "fill_values": fill_values,
        "imputed_columns": [col for col, n in counts.items() if n > 0],
        "skipped_columns": [col for col in target_columns if col not in fill_values],
        "imputed_counts": counts,
    }


def _missing_stats(
    df: pd.DataFrame,
) -> tuple[int, dict[str, int], dict[str, float]]:
    """Retorna (n_linhas, contagem de nulos, proporção de nulos) por coluna."""
    n_rows = len(df)
    counts = {col: int(df[col].isna().sum()) for col in df.columns}
    fractions = {col: (counts[col] / n_rows if n_rows else 0.0) for col in df.columns}
    return n_rows, counts, fractions


def _missing_column_error(column: str) -> dict[str, Any]:
    """Violação: coluna obrigatória ausente do dataset."""
    return ValidationErrorReport(
        field=column,
        message=f"Coluna obrigatória ausente: {column}",
        error_type="missing_column",
    ).model_dump()


def _threshold_error(column: str, fraction: float, threshold: float) -> dict[str, Any]:
    """Violação: proporção de nulos acima do limite tolerado."""
    return ValidationErrorReport(
        field=column,
        message=f"Proporção de nulos {fraction:.4f} excede o limite {threshold}",
        error_type="missing_values",
        value=fraction,
    ).model_dump()


def _required_column_violations(
    required_columns: list[str], existing_columns: list[str]
) -> list[dict[str, Any]]:
    """Violações para colunas obrigatórias ausentes do dataset."""
    return [
        _missing_column_error(col)
        for col in required_columns
        if col not in existing_columns
    ]


def _threshold_violations(
    check_columns: list[str], fractions: dict[str, float], threshold: float
) -> list[dict[str, Any]]:
    """Violações para colunas cuja proporção de nulos excede o limite."""
    return [
        _threshold_error(col, fractions[col], threshold)
        for col in check_columns
        if fractions[col] > threshold
    ]


def _collect_missing_violations(
    *,
    existing_columns: list[str],
    fractions: dict[str, float],
    threshold: float,
    required_columns: list[str] | None,
) -> list[dict[str, Any]]:
    """Reúne as violações de nulos (colunas obrigatórias e limite de proporção)."""
    if required_columns is None:
        return _threshold_violations(existing_columns, fractions, threshold)
    check_columns = [col for col in required_columns if col in existing_columns]
    return _required_column_violations(required_columns, existing_columns) + (
        _threshold_violations(check_columns, fractions, threshold)
    )
