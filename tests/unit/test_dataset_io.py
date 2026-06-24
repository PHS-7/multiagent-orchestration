import pandas as pd
import pytest

from src.common.dataset_io import read_csv, summarize_dataframe, write_csv
from src.common.schemas import DatasetSummary


def test_read_csv_reads_dataframe(tmp_path):
    src = tmp_path / "data.csv"
    expected = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
    expected.to_csv(src, index=False)

    loaded = read_csv(src)

    pd.testing.assert_frame_equal(loaded, expected)


def test_read_csv_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_csv(tmp_path / "does_not_exist.csv")


def test_write_csv_creates_output_and_dirs(tmp_path):
    df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
    out = tmp_path / "nested" / "deep" / "out.csv"

    result = write_csv(df, out)

    assert result == out
    assert out.is_file()
    pd.testing.assert_frame_equal(pd.read_csv(out), df)


def test_write_csv_refuses_to_overwrite_input(tmp_path):
    src = tmp_path / "data.csv"
    df = pd.DataFrame({"a": [1, 2]})
    df.to_csv(src, index=False)

    with pytest.raises(ValueError):
        write_csv(df, src, input_path=src)


def test_write_csv_refuses_input_overwrite_with_different_path_form(tmp_path):
    src = tmp_path / "data.csv"
    df = pd.DataFrame({"a": [1]})
    df.to_csv(src, index=False)
    (tmp_path / "sub").mkdir()
    equivalent = tmp_path / "sub" / ".." / "data.csv"

    with pytest.raises(ValueError):
        write_csv(df, equivalent, input_path=src)


def test_write_csv_refuses_existing_output_without_overwrite(tmp_path):
    out = tmp_path / "out.csv"
    out.write_text("preexisting")
    df = pd.DataFrame({"a": [1]})

    with pytest.raises(FileExistsError):
        write_csv(df, out)


def test_write_csv_allows_overwrite_when_requested(tmp_path):
    out = tmp_path / "out.csv"
    out.write_text("preexisting")
    df = pd.DataFrame({"a": [1, 2]})

    write_csv(df, out, overwrite=True)

    pd.testing.assert_frame_equal(pd.read_csv(out), df)


def test_summarize_dataframe_matches_schema(tmp_path):
    df = pd.DataFrame({"a": [1, 2, None], "b": ["x", "y", "z"]})

    summary = summarize_dataframe(df)

    assert summary["n_rows"] == 3
    assert summary["n_columns"] == 2
    assert summary["columns"] == ["a", "b"]
    assert summary["missing_values"]["a"] == 1
    assert summary["missing_values"]["b"] == 0
    # O resumo deve validar contra o schema sem levantar exceção.
    DatasetSummary.model_validate(summary)
