"""Testes da consolidação de métricas (multi-seed, long/tidy) para o TCC."""

import math

import pandas as pd

from src.experiments.collect_data_metrics import (
    collect_data_metrics,
    save_data_metrics_run,
)
from src.experiments.consolidate_metrics import (
    aggregate_long,
    paired_downstream_deltas,
    summarize_software,
)
from src.experiments.evaluate_downstream import save_downstream_run


def _downstream_long(seeds, *, baseline_acc, mcp_acc):
    """Constrói um DataFrame downstream long/tidy para múltiplas seeds."""
    rows = []
    for seed in seeds:
        for scenario, acc in (("baseline", baseline_acc), ("mcp", mcp_acc)):
            rows.append(
                {
                    "dataset": "titanic",
                    "seed": seed,
                    "scenario": scenario,
                    "task": "classification",
                    "metric": "accuracy",
                    "value": acc + seed * 0.001,
                }
            )
    return pd.DataFrame(rows)


# 11. com 3 seeds, o agregado tem n_obs=3; por seed tem n_obs=1
def test_aggregate_distinguishes_by_seed_and_aggregate():
    df = _downstream_long([1, 2, 3], baseline_acc=0.80, mcp_acc=0.80)

    by_seed = aggregate_long(df, ["dataset", "seed", "task", "scenario", "metric"])
    assert (by_seed["n_obs"] == 1).all()
    # std indefinido com uma única observação
    assert by_seed["std"].isna().all()

    aggregate = aggregate_long(df, ["dataset", "task", "scenario", "metric"])
    # 3 seeds por cenário => n_obs == 3
    assert (aggregate["n_obs"] == 3).all()
    assert (aggregate["std"] > 0).all()


# 9. o agregado não inclui seed no groupby
def test_aggregate_has_no_seed_column():
    df = _downstream_long([1, 2], baseline_acc=0.8, mcp_acc=0.8)
    aggregate = aggregate_long(df, ["dataset", "task", "scenario", "metric"])
    assert "seed" not in aggregate.columns


# 10/11. paired_downstream_deltas calcula delta baseline vs MCP
def test_paired_deltas_computes_baseline_vs_mcp():
    df = _downstream_long([1], baseline_acc=0.80, mcp_acc=0.82)
    deltas = paired_downstream_deltas(df)

    assert list(deltas.columns) == [
        "dataset",
        "seed",
        "task",
        "metric",
        "baseline_value",
        "mcp_value",
        "delta_mcp_minus_baseline",
    ]
    row = deltas.iloc[0]
    expected = row["mcp_value"] - row["baseline_value"]
    assert math.isclose(row["delta_mcp_minus_baseline"], expected)
    assert math.isclose(row["delta_mcp_minus_baseline"], 0.02)


# 11. rodar duas seeds não sobrescreve métricas da primeira
def test_run_files_per_seed_do_not_overwrite(tmp_path):
    csv_in = tmp_path / "d.csv"
    pd.DataFrame({"x": [1.0, None, 3.0], "y": ["a", "b", "b"]}).to_csv(csv_in, index=False)
    metrics = collect_data_metrics({"raw": str(csv_in)})

    runs = tmp_path / "runs"
    save_data_metrics_run(
        metrics, runs / "titanic_seed1_data_metrics.csv",
        dataset="titanic", seed=1, timestamp_utc="t1",
    )
    save_data_metrics_run(
        metrics, runs / "titanic_seed2_data_metrics.csv",
        dataset="titanic", seed=2, timestamp_utc="t2",
    )

    files = sorted(runs.glob("*_data_metrics.csv"))
    assert len(files) == 2  # a primeira seed não foi sobrescrita


# 1/3/11. CSVs por execução são long/tidy e carregam dataset, seed, metric, value
def test_run_files_are_long_tidy_with_required_columns(tmp_path):
    csv_in = tmp_path / "d.csv"
    pd.DataFrame({"x": [1.0, None, 3.0], "y": ["a", "b", "b"]}).to_csv(csv_in, index=False)
    metrics = collect_data_metrics({"raw": str(csv_in)})

    data_path = tmp_path / "titanic_seed7_data_metrics.csv"
    save_data_metrics_run(
        metrics, data_path, dataset="titanic", seed=7, timestamp_utc="t"
    )
    out = pd.read_csv(data_path)
    for col in ("dataset", "seed", "stage", "metric", "value", "timestamp_utc"):
        assert col in out.columns
    assert (out["dataset"] == "titanic").all()
    assert (out["seed"] == 7).all()
    assert set(out["metric"]) == {"n_rows", "n_columns", "n_duplicates", "total_missing"}


def test_downstream_run_file_is_long_tidy(tmp_path):
    metrics = {
        "baseline": {"task": "classification", "accuracy": 0.8, "precision": 0.8,
                     "recall": 0.8, "f1": 0.8},
        "mcp": {"task": "classification", "accuracy": 0.81, "precision": 0.81,
                "recall": 0.81, "f1": 0.81},
    }
    path = tmp_path / "titanic_seed3_downstream_metrics.csv"
    save_downstream_run(metrics, path, dataset="titanic", seed=3, timestamp_utc="t")

    out = pd.read_csv(path)
    for col in ("dataset", "seed", "scenario", "task", "metric", "value", "timestamp_utc"):
        assert col in out.columns
    assert set(out["scenario"]) == {"baseline", "mcp"}
    assert set(out["metric"]) == {"accuracy", "precision", "recall", "f1"}


def test_summarize_software_groups_baseline_vs_mcp():
    df = pd.DataFrame(
        {
            "component": ["baseline", "orchestrator_mcp", "mcp_servers"],
            "files": [3, 5, 7],
            "loc": [189, 568, 766],
            "sloc": [128, 405, 500],
            "total_cc": [7, 83, 118],
            "avg_cc": [1.75, 2.0, 2.88],
            "direct_tool_imports": [2, 0, 2],
        }
    )
    out = summarize_software(df)
    mcp_loc = out[(out["approach"] == "mcp") & (out["metric"] == "loc")].iloc[0]
    assert mcp_loc["n_obs"] == 2
    assert mcp_loc["min"] == 568
    assert mcp_loc["max"] == 766
