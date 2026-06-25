import pandas as pd

from src.experiments.collect_data_metrics import (
    collect_data_metrics,
    dataset_metrics,
    save_data_metrics,
)


# 3. métricas de dados retornam nulos, duplicatas e estatísticas numéricas
def test_dataset_metrics_reports_missing_dupes_and_numeric_stats():
    df = pd.DataFrame({"x": [1.0, 1.0, None, 4.0], "y": ["a", "a", "b", "b"]})

    metrics = dataset_metrics(df)

    assert metrics["n_rows"] == 4
    assert metrics["n_columns"] == 2
    assert metrics["missing_values"]["x"] == 1
    assert metrics["missing_proportion"]["x"] == 0.25
    assert metrics["n_duplicates"] == 1  # linha (1.0, "a") repetida
    assert metrics["numeric_stats"]["x"]["min"] == 1.0
    assert metrics["numeric_stats"]["x"]["max"] == 4.0


def test_save_data_metrics_writes_csv_and_json(tmp_path):
    csv_in = tmp_path / "d.csv"
    pd.DataFrame({"x": [1.0, None], "y": ["a", "b"]}).to_csv(csv_in, index=False)

    metrics = collect_data_metrics({"d": str(csv_in)})
    save_data_metrics(metrics, tmp_path / "m.csv", tmp_path / "m.json")

    assert (tmp_path / "m.csv").is_file()
    assert (tmp_path / "m.json").is_file()
    assert metrics["d"]["missing_values"]["x"] == 1
