"""Consolida as métricas experimentais em tabelas-resumo para o TCC.

Lê os artefatos já gerados pelo harness experimental e produz tabelas
agregadas (long/tidy) com ``n_obs``, ``mean``, ``std``, ``min`` e ``max``
por grupo e métrica, separadas em três eixos:

* métricas de software (custo/complexidade de código);
* qualidade dos dados (perfil dos datasets em cada estágio);
* desempenho downstream (modelo treinado sobre os dados processados).

Entradas (caminhos relativos à raiz do repositório):
    artifacts/metrics/software_metrics.csv
    artifacts/metrics/data_metrics.csv
    artifacts/downstream/downstream_metrics.csv
    artifacts/reports/final_experiment_report.json  (opcional)

Saídas:
    artifacts/metrics/summary_software_metrics.csv
    artifacts/metrics/summary_data_metrics.csv
    artifacts/downstream/summary_downstream_metrics.csv

Observação metodológica
------------------------
A coluna ``n_obs`` deixa explícito sobre quantas observações cada estatística
foi calculada. Com uma única semente, ``std`` fica indefinido e
``min == max == mean``; isso é esperado e não deve ser lido como estabilidade.

Uso:
    poetry run python -m src.experiments.consolidate_metrics
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]

SOFTWARE_CSV = REPO_ROOT / "artifacts" / "metrics" / "software_metrics.csv"
DATA_CSV = REPO_ROOT / "artifacts" / "metrics" / "data_metrics.csv"
DOWNSTREAM_CSV = REPO_ROOT / "artifacts" / "downstream" / "downstream_metrics.csv"
REPORT_JSON = REPO_ROOT / "artifacts" / "reports" / "final_experiment_report.json"

SUMMARY_SOFTWARE_CSV = REPO_ROOT / "artifacts" / "metrics" / "summary_software_metrics.csv"
SUMMARY_DATA_CSV = REPO_ROOT / "artifacts" / "metrics" / "summary_data_metrics.csv"
SUMMARY_DOWNSTREAM_CSV = REPO_ROOT / "artifacts" / "downstream" / "summary_downstream_metrics.csv"

# Componentes da arquitetura proposta agrupados como abordagem "mcp".
MCP_COMPONENTS = ("orchestrator_mcp", "mcp_servers")

SOFTWARE_METRICS = ("files", "loc", "sloc", "total_cc", "avg_cc", "direct_tool_imports")
DATA_METRICS = ("n_rows", "n_columns", "n_duplicates", "total_missing")
CLASSIFICATION_METRICS = ("accuracy", "precision", "recall", "f1")
REGRESSION_METRICS = ("mae", "rmse", "r2")

_STAT_COLUMNS = ["n_obs", "mean", "std", "min", "max"]


def _stats(values: pd.Series) -> dict[str, float]:
    """Estatísticas-resumo de uma série numérica.

    ``std`` usa ``ddof=1`` (amostral) e fica vazio quando ``n_obs < 2``.
    """
    numeric = pd.to_numeric(values, errors="coerce").dropna()
    n = int(numeric.shape[0])
    if n == 0:
        return {"n_obs": 0, "mean": None, "std": None, "min": None, "max": None}
    return {
        "n_obs": n,
        "mean": float(numeric.mean()),
        "std": float(numeric.std(ddof=1)) if n > 1 else None,
        "min": float(numeric.min()),
        "max": float(numeric.max()),
    }


def _read_report_context() -> dict[str, object]:
    """Extrai dataset/seed/task do relatório final, se existir."""
    if not REPORT_JSON.exists():
        return {"dataset": None, "seed": None, "task": None}
    report = json.loads(REPORT_JSON.read_text(encoding="utf-8"))
    return {
        "dataset": report.get("dataset"),
        "seed": report.get("seed"),
        "task": report.get("task"),
    }


def summarize_software(df: pd.DataFrame) -> pd.DataFrame:
    """Compara baseline x arquitetura MCP por métrica de software.

    A abordagem ``mcp`` agrega ``orchestrator_mcp`` e ``mcp_servers``; com dois
    componentes, ``std``/``min``/``max`` refletem a dispersão real entre eles.
    """
    approach = df["component"].map(
        lambda c: "mcp" if c in MCP_COMPONENTS else "baseline"
    )
    df = df.assign(approach=approach)

    rows: list[dict[str, object]] = []
    for app in ("baseline", "mcp"):
        subset = df[df["approach"] == app]
        for metric in SOFTWARE_METRICS:
            if metric not in subset.columns:
                continue
            stats = _stats(subset[metric])
            rows.append({"approach": app, "metric": metric, **stats})
    return pd.DataFrame(rows, columns=["approach", "metric", *_STAT_COLUMNS])


def summarize_data(df: pd.DataFrame, context: dict[str, object]) -> pd.DataFrame:
    """Resumo de qualidade dos dados por estágio (raw/noisy/baseline/mcp)."""
    rows: list[dict[str, object]] = []
    for stage in df["dataset"].tolist():
        subset = df[df["dataset"] == stage]
        for metric in DATA_METRICS:
            if metric not in subset.columns:
                continue
            stats = _stats(subset[metric])
            rows.append(
                {
                    "dataset": context.get("dataset"),
                    "seed": context.get("seed"),
                    "stage": stage,
                    "metric": metric,
                    **stats,
                }
            )
    columns = ["dataset", "seed", "stage", "metric", *_STAT_COLUMNS]
    return pd.DataFrame(rows, columns=columns)


def summarize_downstream(df: pd.DataFrame, context: dict[str, object]) -> pd.DataFrame:
    """Resumo de desempenho downstream por cenário, métrica e tarefa.

    Titanic (classificação) consolida accuracy/precision/recall/f1.
    California Housing (regressão) consolidaria MAE/RMSE/R2; quando não há
    linhas dessa tarefa nos artefatos, as métricas são emitidas com
    ``n_obs == 0`` para tornar a ausência explícita, sem fabricar valores.
    """
    rows: list[dict[str, object]] = []

    by_task = {
        "classification": CLASSIFICATION_METRICS,
        "regression": REGRESSION_METRICS,
    }
    for task, metrics in by_task.items():
        task_df = df[df["task"] == task] if "task" in df.columns else df.iloc[0:0]
        scenarios = task_df["scenario"].tolist() if not task_df.empty else ["baseline", "mcp"]
        for scenario in scenarios:
            subset = task_df[task_df["scenario"] == scenario]
            for metric in metrics:
                if metric in subset.columns and not subset.empty:
                    stats = _stats(subset[metric])
                else:
                    stats = {"n_obs": 0, "mean": None, "std": None, "min": None, "max": None}
                rows.append(
                    {
                        "dataset": context.get("dataset"),
                        "seed": context.get("seed"),
                        "task": task,
                        "scenario": scenario,
                        "metric": metric,
                        **stats,
                    }
                )
    columns = ["dataset", "seed", "task", "scenario", "metric", *_STAT_COLUMNS]
    return pd.DataFrame(rows, columns=columns)


def consolidate() -> dict[str, Path]:
    """Lê os artefatos, gera e grava as três tabelas-resumo."""
    context = _read_report_context()

    software = summarize_software(pd.read_csv(SOFTWARE_CSV))
    data = summarize_data(pd.read_csv(DATA_CSV), context)
    downstream = summarize_downstream(pd.read_csv(DOWNSTREAM_CSV), context)

    SUMMARY_SOFTWARE_CSV.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_DOWNSTREAM_CSV.parent.mkdir(parents=True, exist_ok=True)

    software.to_csv(SUMMARY_SOFTWARE_CSV, index=False)
    data.to_csv(SUMMARY_DATA_CSV, index=False)
    downstream.to_csv(SUMMARY_DOWNSTREAM_CSV, index=False)

    return {
        "software": SUMMARY_SOFTWARE_CSV,
        "data": SUMMARY_DATA_CSV,
        "downstream": SUMMARY_DOWNSTREAM_CSV,
    }


def main() -> None:
    context = _read_report_context()
    outputs = consolidate()
    print("Contexto experimental:", context)
    for name, path in outputs.items():
        print(f"  {name}: {path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
