from datetime import datetime

from src.common.audit import build_operation_report, utc_timestamp
from src.common.schemas import OperationReport


def test_utc_timestamp_is_iso_and_utc():
    ts = utc_timestamp()

    parsed = datetime.fromisoformat(ts)
    assert parsed.tzinfo is not None
    assert parsed.utcoffset().total_seconds() == 0


def test_build_operation_report_has_required_fields():
    report = build_operation_report(
        "clean_missing",
        input_path="datasets/raw/titanic.csv",
        output_path="datasets/processed/titanic.csv",
    )

    assert report["operation"] == "clean_missing"
    assert report["input_path"] == "datasets/raw/titanic.csv"
    assert report["output_path"] == "datasets/processed/titanic.csv"
    assert report["status"] == "success"
    assert report["details"] == {}
    # timestamp presente e parseável.
    datetime.fromisoformat(report["timestamp"])


def test_build_operation_report_includes_metrics_when_provided():
    before = {"n_rows": 100, "missing": 10}
    after = {"n_rows": 100, "missing": 0}

    report = build_operation_report(
        "impute_missing",
        metrics_before=before,
        metrics_after=after,
    )

    assert report["metrics_before"] == before
    assert report["metrics_after"] == after


def test_build_operation_report_defaults_metrics_to_none():
    report = build_operation_report("noop")

    assert report["metrics_before"] is None
    assert report["metrics_after"] is None


def test_build_operation_report_coerces_path_objects(tmp_path):
    report = build_operation_report(
        "encode",
        input_path=tmp_path / "in.csv",
        output_path=tmp_path / "out.csv",
    )

    assert isinstance(report["input_path"], str)
    assert isinstance(report["output_path"], str)
    assert report["input_path"].endswith("in.csv")


def test_build_operation_report_validates_against_schema():
    report = build_operation_report(
        "encode",
        input_path="a.csv",
        output_path="b.csv",
        metrics_before={"x": 1},
        metrics_after={"x": 2},
        details={"columns": ["sex"]},
    )

    model = OperationReport.model_validate(report)

    assert model.operation == "encode"
    assert model.details == {"columns": ["sex"]}
    assert model.timestamp.utcoffset().total_seconds() == 0
