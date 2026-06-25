import pandas as pd
import pytest

from src.experiments.generate_noise import generate_noise


def _raw_csv(path) -> str:
    df = pd.DataFrame(
        {"a": [float(i) for i in range(20)], "b": ["x", "y"] * 10}
    )
    df.to_csv(path, index=False)
    return str(path)


# 1. reprodutível com a mesma semente
def test_generate_noise_reproducible_with_same_seed(tmp_path):
    raw = _raw_csv(tmp_path / "raw.csv")

    first = generate_noise(raw, tmp_path / "n1.csv", seed=123)
    second = generate_noise(raw, tmp_path / "n2.csv", seed=123)

    pd.testing.assert_frame_equal(
        pd.read_csv(tmp_path / "n1.csv"), pd.read_csv(tmp_path / "n2.csv")
    )
    assert first["missing_cells_inserted"] == second["missing_cells_inserted"]
    assert first["duplicates_added"] == second["duplicates_added"]
    assert first["rows_after"] == second["rows_after"]


# 2. não sobrescreve o arquivo original
def test_generate_noise_does_not_overwrite_input(tmp_path):
    raw = _raw_csv(tmp_path / "raw.csv")
    with pytest.raises(ValueError, match="sobrescrever o dataset de entrada"):
        generate_noise(raw, raw, seed=1)


def test_generate_noise_report_has_envelope_fields(tmp_path):
    raw = _raw_csv(tmp_path / "raw.csv")
    report = generate_noise(raw, tmp_path / "n.csv", seed=7, dataset="demo")

    for field in ("scenario", "dataset", "seed", "timestamp_utc"):
        assert field in report
    assert report["dataset"] == "demo"
    assert report["rows_after"] >= report["rows_before"]  # duplicatas adicionadas
