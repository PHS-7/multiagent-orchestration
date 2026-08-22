"""Avaliação downstream (ML) sobre os datasets processados.

Classificação (Titanic) → accuracy/precision/recall/f1.
Regressão (California) → MAE/RMSE/R². A partição treino/teste usa a mesma
semente para baseline e MCP, garantindo comparação justa. Não usa LLM.
"""

import csv
import json
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

# Métricas downstream relevantes por tarefa (long/tidy).
DOWNSTREAM_METRIC_KEYS = {
    "classification": ("accuracy", "precision", "recall", "f1"),
    "regression": ("mae", "rmse", "r2"),
}
DOWNSTREAM_RUN_FIELDS = (
    "dataset",
    "seed",
    "scenario",
    "task",
    "metric",
    "value",
    "timestamp_utc",
)


def _eval_classification(
    X: pd.DataFrame, y: pd.Series, seed: int, test_size: float
) -> dict[str, Any]:
    stratify = y if y.nunique() > 1 else None
    x_train, x_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=stratify
    )
    model = LogisticRegression(max_iter=1000)
    model.fit(x_train, y_train)
    pred = model.predict(x_test)
    return {
        "task": "classification",
        "n_train": len(x_train),
        "n_test": len(x_test),
        "accuracy": float(accuracy_score(y_test, pred)),
        "precision": float(precision_score(y_test, pred, average="weighted", zero_division=0)),
        "recall": float(recall_score(y_test, pred, average="weighted", zero_division=0)),
        "f1": float(f1_score(y_test, pred, average="weighted", zero_division=0)),
    }


def _eval_regression(
    X: pd.DataFrame, y: pd.Series, seed: int, test_size: float
) -> dict[str, Any]:
    x_train, x_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed
    )
    model = LinearRegression()
    model.fit(x_train, y_train)
    pred = model.predict(x_test)
    return {
        "task": "regression",
        "n_train": len(x_train),
        "n_test": len(x_test),
        "mae": float(mean_absolute_error(y_test, pred)),
        "rmse": float(mean_squared_error(y_test, pred)) ** 0.5,
        "r2": float(r2_score(y_test, pred)),
    }


def evaluate_downstream(
    processed_path: str | Path,
    *,
    target: str,
    task: str,
    seed: int,
    test_size: float = 0.25,
) -> dict[str, Any]:
    """Treina um modelo simples no dataset processado e devolve as métricas."""
    df = pd.read_csv(processed_path)
    if target not in df.columns:
        return {"task": task, "error": f"coluna alvo ausente: {target!r}"}
    df = df.dropna(subset=[target])
    features = df.drop(columns=[target]).select_dtypes(include="number")
    y = df[target]
    if task == "classification":
        return _eval_classification(features, y, seed, test_size)
    return _eval_regression(features, y, seed, test_size)


def evaluate_scenarios(
    scenarios: dict[str, str], *, target: str, task: str, seed: int
) -> dict[str, Any]:
    """Avalia cada cenário (label -> caminho do dataset processado)."""
    return {
        label: evaluate_downstream(path, target=target, task=task, seed=seed)
        for label, path in scenarios.items()
    }


def save_downstream(
    metrics: dict[str, Any], csv_path: str | Path, json_path: str | Path
) -> None:
    """Persiste as métricas downstream em JSON e CSV."""
    Path(json_path).parent.mkdir(parents=True, exist_ok=True)
    Path(json_path).write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    records = [{"scenario": label, **values} for label, values in metrics.items()]
    fieldnames = sorted({key for record in records for key in record})
    with Path(csv_path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


def downstream_long_rows(
    metrics: dict[str, Any], *, dataset: str, seed: int, timestamp_utc: str
) -> list[dict[str, Any]]:
    """Converte as métricas downstream por cenário em linhas long/tidy.

    Cada linha carrega ``dataset``, ``seed``, ``scenario``, ``task``,
    ``metric``, ``value`` e ``timestamp_utc``. Apenas métricas presentes e
    compatíveis com a tarefa são emitidas (sem fabricar valores).
    """
    rows: list[dict[str, Any]] = []
    for scenario, values in metrics.items():
        task = values.get("task")
        for metric in DOWNSTREAM_METRIC_KEYS.get(task, ()):
            if metric not in values:
                continue
            rows.append(
                {
                    "dataset": dataset,
                    "seed": seed,
                    "scenario": scenario,
                    "task": task,
                    "metric": metric,
                    "value": values[metric],
                    "timestamp_utc": timestamp_utc,
                }
            )
    return rows


def save_downstream_run(
    metrics: dict[str, Any],
    csv_path: str | Path,
    *,
    dataset: str,
    seed: int,
    timestamp_utc: str,
) -> None:
    """Persiste as métricas downstream de UMA execução em CSV long/tidy.

    Arquivo por execução (não sobrescreve outras seeds).
    """
    rows = downstream_long_rows(
        metrics, dataset=dataset, seed=seed, timestamp_utc=timestamp_utc
    )
    Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
    with Path(csv_path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(DOWNSTREAM_RUN_FIELDS))
        writer.writeheader()
        writer.writerows(rows)
