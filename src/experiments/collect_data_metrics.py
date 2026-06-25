"""Coleta de métricas de qualidade dos dados (raw, noisy e processados).

Computa as métricas diretamente com pandas (não importa ferramentas dos
servidores), comparando os datasets em cada etapa do experimento.
"""

import csv
import json
from pathlib import Path
from typing import Any

import pandas as pd


def _numeric_stats(df: pd.DataFrame) -> dict[str, dict[str, float]]:
    numeric = df.select_dtypes(include="number")
    return {
        col: {
            "mean": float(numeric[col].mean()),
            "std": float(numeric[col].std(ddof=0)),
            "min": float(numeric[col].min()),
            "max": float(numeric[col].max()),
        }
        for col in numeric.columns
    }


def _proportions(missing: dict[str, int], n_rows: int) -> dict[str, float]:
    return {col: (count / n_rows if n_rows else 0.0) for col, count in missing.items()}


def dataset_metrics(source: str | Path | pd.DataFrame) -> dict[str, Any]:
    """Métricas de um dataset: linhas, colunas, nulos, duplicatas, tipos, stats."""
    df = source if isinstance(source, pd.DataFrame) else pd.read_csv(source)
    n_rows = len(df)
    missing = {col: int(df[col].isna().sum()) for col in df.columns}
    return {
        "n_rows": n_rows,
        "n_columns": int(df.shape[1]),
        "missing_values": missing,
        "missing_proportion": _proportions(missing, n_rows),
        "n_duplicates": int(df.duplicated().sum()),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "numeric_stats": _numeric_stats(df),
    }


def collect_data_metrics(sources: dict[str, str]) -> dict[str, Any]:
    """Computa métricas para cada dataset rotulado em ``sources`` (label -> path)."""
    return {label: dataset_metrics(path) for label, path in sources.items()}


def save_data_metrics(
    metrics: dict[str, Any], csv_path: str | Path, json_path: str | Path
) -> None:
    """Persiste as métricas de dados em JSON (detalhado) e CSV (resumo)."""
    Path(json_path).parent.mkdir(parents=True, exist_ok=True)
    Path(json_path).write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    rows = [
        {
            "dataset": label,
            "n_rows": m["n_rows"],
            "n_columns": m["n_columns"],
            "n_duplicates": m["n_duplicates"],
            "total_missing": sum(m["missing_values"].values()),
        }
        for label, m in metrics.items()
    ]
    with Path(csv_path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["dataset", "n_rows", "n_columns", "n_duplicates", "total_missing"],
        )
        writer.writeheader()
        writer.writerows(rows)
