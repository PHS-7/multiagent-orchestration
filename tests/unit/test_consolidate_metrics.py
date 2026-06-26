"""Testes unitários da consolidação de métricas para o TCC."""

import math

import pandas as pd

from src.experiments.consolidate_metrics import (
    summarize_data,
    summarize_downstream,
    summarize_software,
)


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

    base_loc = out[(out["approach"] == "baseline") & (out["metric"] == "loc")].iloc[0]
    assert base_loc["n_obs"] == 1
    assert base_loc["mean"] == 189
    assert base_loc["min"] == base_loc["max"] == 189
    assert math.isnan(base_loc["std"]) or base_loc["std"] is None

    # A abordagem mcp agrega os dois componentes (n_obs == 2, std definido).
    mcp_loc = out[(out["approach"] == "mcp") & (out["metric"] == "loc")].iloc[0]
    assert mcp_loc["n_obs"] == 2
    assert mcp_loc["min"] == 568
    assert mcp_loc["max"] == 766
    assert mcp_loc["std"] > 0


def test_summarize_data_carries_context_and_stages():
    df = pd.DataFrame(
        {
            "dataset": ["raw", "noisy", "baseline", "mcp"],
            "n_rows": [891, 980, 891, 891],
            "n_columns": [12, 12, 1596, 1596],
            "n_duplicates": [0, 89, 0, 0],
            "total_missing": [866, 1948, 0, 0],
        }
    )
    out = summarize_data(df, {"dataset": "titanic", "seed": 5})
    assert set(out["stage"]) == {"raw", "noisy", "baseline", "mcp"}
    assert (out["dataset"] == "titanic").all()
    assert (out["seed"] == 5).all()
    assert (out["n_obs"] == 1).all()


def test_summarize_downstream_marks_missing_regression():
    df = pd.DataFrame(
        {
            "scenario": ["baseline", "mcp"],
            "task": ["classification", "classification"],
            "accuracy": [0.789, 0.789],
            "precision": [0.787, 0.787],
            "recall": [0.789, 0.789],
            "f1": [0.786, 0.786],
        }
    )
    out = summarize_downstream(df, {"dataset": "titanic", "seed": 5})

    clf = out[out["task"] == "classification"]
    assert set(clf["metric"]) == {"accuracy", "precision", "recall", "f1"}
    assert (clf["n_obs"] == 1).all()

    # Sem dados de regressão, as métricas de California saem com n_obs == 0.
    reg = out[out["task"] == "regression"]
    assert not reg.empty
    assert (reg["n_obs"] == 0).all()
