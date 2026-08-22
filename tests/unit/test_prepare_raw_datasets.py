import pandas as pd
import pytest

from src.experiments import prepare_raw_datasets as prep


def _fake_california_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "MedInc": [1.0, 2.0, 3.0],
            "HouseAge": [10.0, 20.0, 30.0],
            prep.CALIFORNIA_TARGET: [0.5, 1.5, 2.5],
        }
    )


@pytest.fixture
def no_network_california(monkeypatch):
    monkeypatch.setattr(prep, "_load_california_frame", _fake_california_frame)


def test_raw_dir_is_created(tmp_path):
    created = prep.raw_dir(tmp_path)
    assert created.is_dir()
    assert created == tmp_path / "datasets" / "raw"


def test_prepare_creates_required_files(tmp_path, no_network_california):
    report = prep.prepare_raw_datasets(tmp_path, synthetic_titanic=True)

    raw = tmp_path / "datasets" / "raw"
    assert (raw / "titanic.csv").is_file()
    assert (raw / "california.csv").is_file()
    assert (raw / "california_housing.csv").is_file()

    california = pd.read_csv(raw / "california_housing.csv")
    assert prep.CALIFORNIA_TARGET in california.columns
    titanic = pd.read_csv(raw / "titanic.csv")
    assert "Survived" in titanic.columns
    assert set(titanic["Survived"].unique()) <= {0, 1}

    assert report["datasets"]["california"]["status"]["california.csv"] == "written"


def test_california_filenames_share_content(tmp_path, no_network_california):
    prep.prepare_california(tmp_path)
    raw = tmp_path / "datasets" / "raw"
    pd.testing.assert_frame_equal(
        pd.read_csv(raw / "california.csv"),
        pd.read_csv(raw / "california_housing.csv"),
    )


def test_synthetic_titanic_is_reproducible():
    first = prep.generate_synthetic_titanic(seed=7)
    second = prep.generate_synthetic_titanic(seed=7)
    pd.testing.assert_frame_equal(first, second)


def test_synthetic_titanic_report_flags_not_for_final_use(tmp_path):
    report = prep.prepare_titanic(tmp_path, synthetic=True)
    assert report["synthetic"] is True
    assert "warning" in report
    assert "smoke" in report["warning"].lower()


def test_titanic_from_source_is_copied(tmp_path):
    source = tmp_path / "external_titanic.csv"
    df = pd.DataFrame({"PassengerId": [1, 2], "Survived": [0, 1]})
    df.to_csv(source, index=False)

    report = prep.prepare_titanic(tmp_path, source=source)

    assert report["status"] == "written"
    assert report["source"] == str(source)
    copied = pd.read_csv(tmp_path / "datasets" / "raw" / "titanic.csv")
    pd.testing.assert_frame_equal(copied, df)


def test_missing_source_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="Fonte do Titanic"):
        prep.prepare_titanic(tmp_path, source=tmp_path / "nope.csv")


def test_titanic_without_source_or_synthetic_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="sem fonte configurada"):
        prep.prepare_titanic(tmp_path)


def test_prepare_is_idempotent_and_does_not_overwrite(tmp_path, no_network_california):
    prep.prepare_raw_datasets(tmp_path, synthetic_titanic=True)
    titanic_path = tmp_path / "datasets" / "raw" / "titanic.csv"
    before = titanic_path.read_text()

    report = prep.prepare_raw_datasets(tmp_path, synthetic_titanic=True)

    assert report["datasets"]["titanic"]["status"] == "exists"
    assert report["datasets"]["california"]["status"]["california.csv"] == "exists"
    assert titanic_path.read_text() == before
