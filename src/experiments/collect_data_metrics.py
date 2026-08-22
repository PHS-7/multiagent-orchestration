"""Coleta de métricas de qualidade dos dados (raw, noisy e processados).

Computa as métricas diretamente com pandas (não importa ferramentas dos
servidores), comparando os datasets em cada etapa do experimento.
"""

import csv
import json
from pathlib import Path
from typing import Any

import pandas as pd

# Métricas de dados consolidadas por estágio (long/tidy).
DATA_METRIC_KEYS = ("n_rows", "n_columns", "n_duplicates", "total_missing")
DATA_RUN_FIELDS = ("dataset", "seed", "stage", "metric", "value", "timestamp_utc")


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


def _stage_metric_values(metrics_one: dict[str, Any]) -> dict[str, int]:
    """Reduz as métricas detalhadas de um estágio às quatro métricas-chave."""
    return {
        "n_rows": int(metrics_one["n_rows"]),
        "n_columns": int(metrics_one["n_columns"]),
        "n_duplicates": int(metrics_one["n_duplicates"]),
        "total_missing": int(sum(metrics_one["missing_values"].values())),
    }


def data_metrics_long_rows(
    metrics: dict[str, Any], *, dataset: str, seed: int, timestamp_utc: str
) -> list[dict[str, Any]]:
    """Converte as métricas por estágio em linhas long/tidy.

    Cada linha carrega ``dataset``, ``seed``, ``stage``, ``metric``, ``value``
    e ``timestamp_utc`` (estágios: raw/noisy/baseline/mcp).
    """
    rows: list[dict[str, Any]] = []
    for stage, metrics_one in metrics.items():
        for metric, value in _stage_metric_values(metrics_one).items():
            rows.append(
                {
                    "dataset": dataset,
                    "seed": seed,
                    "stage": stage,
                    "metric": metric,
                    "value": value,
                    "timestamp_utc": timestamp_utc,
                }
            )
    return rows


def save_data_metrics_run(
    metrics: dict[str, Any],
    csv_path: str | Path,
    *,
    dataset: str,
    seed: int,
    timestamp_utc: str,
) -> None:
    """Persiste as métricas de dados de UMA execução em CSV long/tidy.

    Arquivo por execução (não sobrescreve outras seeds): cada chamada grava um
    CSV próprio identificado por ``dataset``/``seed``.
    """
    rows = data_metrics_long_rows(
        metrics, dataset=dataset, seed=seed, timestamp_utc=timestamp_utc
    )
    Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
    with Path(csv_path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(DATA_RUN_FIELDS))
        writer.writeheader()
        writer.writerows(rows)
