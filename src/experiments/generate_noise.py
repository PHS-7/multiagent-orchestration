"""Geração reprodutível de ruído sintético controlado.

Insere valores ausentes, duplicatas e inconsistência de formatação em colunas
categóricas, de forma determinística por semente. Nunca sobrescreve o dataset
original (a escrita passa pela guarda de :func:`src.common.dataset_io.write_csv`).
"""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype

from src.common.audit import utc_timestamp
from src.common.dataset_io import read_csv, write_csv


def _eligible_cells(df: pd.DataFrame, protected: set) -> list[tuple[int, str]]:
    eligible = [c for c in df.columns if c not in protected]
    return [(row, col) for col in eligible for row in range(len(df))]


def _inject_missing(df: pd.DataFrame, rng: Any, fraction: float, protected: set) -> int:
    cells = _eligible_cells(df, protected)
    k = int(fraction * len(cells))
    if k <= 0:
        return 0
    for j in rng.choice(len(cells), size=k, replace=False):
        row, col = cells[int(j)]
        df.iat[row, df.columns.get_loc(col)] = np.nan
    return k


def _flip_case(value: str, rng: Any) -> str:
    return value.upper() if rng.random() < 0.5 else value.lower()


def _flip_column(df: pd.DataFrame, loc: int, rng: Any, fraction: float) -> int:
    flipped = 0
    for row in range(len(df)):
        value = df.iat[row, loc]
        if isinstance(value, str) and rng.random() < fraction:
            df.iat[row, loc] = _flip_case(value, rng)
            flipped += 1
    return flipped


def _inject_case_noise(
    df: pd.DataFrame, rng: Any, fraction: float, protected: set
) -> int:
    text_cols = [
        c for c in df.columns if c not in protected and not is_numeric_dtype(df[c])
    ]
    return sum(_flip_column(df, df.columns.get_loc(c), rng, fraction) for c in text_cols)


def _inject_duplicates(df: pd.DataFrame, rng: Any, fraction: float) -> tuple[pd.DataFrame, int]:
    k = int(fraction * len(df))
    if k <= 0:
        return df, 0
    rows = rng.choice(len(df), size=k, replace=True)
    duplicates = df.iloc[[int(r) for r in rows]].copy()
    return pd.concat([df, duplicates], ignore_index=True), k


def generate_noise(
    input_path: str | Path,
    output_path: str | Path,
    *,
    seed: int,
    dataset: str | None = None,
    missing_fraction: float = 0.1,
    duplicate_fraction: float = 0.1,
    case_noise_fraction: float = 0.1,
    protected_columns: list[str] | None = None,
) -> dict[str, Any]:
    """Gera um dataset ruidoso e devolve um relatório JSON auditável."""
    protected = set(protected_columns or [])
    original = read_csv(input_path)
    rows_before = len(original)
    columns = max(original.shape[1], 1)
    rng = np.random.default_rng(seed)

    noisy = original.copy()
    missing_cells = _inject_missing(noisy, rng, missing_fraction, protected)
    case_cells = _inject_case_noise(noisy, rng, case_noise_fraction, protected)
    noisy, duplicates_added = _inject_duplicates(noisy, rng, duplicate_fraction)

    write_csv(noisy, output_path, input_path=input_path)

    total_cells = rows_before * columns
    return {
        "scenario": "generate_noise",
        "dataset": dataset or Path(input_path).stem,
        "seed": seed,
        "timestamp_utc": utc_timestamp(),
        "input_path": str(input_path),
        "output_path": str(output_path),
        "rows_before": rows_before,
        "rows_after": len(noisy),
        "missing_cells_inserted": missing_cells,
        "missing_fraction_inserted": missing_cells / total_cells if total_cells else 0.0,
        "duplicates_added": duplicates_added,
        "categorical_noise_cells": case_cells,
    }
