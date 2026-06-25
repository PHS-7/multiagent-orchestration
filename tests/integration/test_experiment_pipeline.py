import json

import pandas as pd
import pytest

from src.experiments.run_all import run_all

ENVELOPE_FIELDS = ("scenario", "dataset", "seed", "timestamp_utc")


@pytest.fixture(scope="module")
def experiment(tmp_path_factory):
    base = tmp_path_factory.mktemp("experiment")
    raw = base / "raw.csv"
    n = 40
    pd.DataFrame(
        {
            "f1": [float(i) for i in range(n)],
            "f2": ["a", "b"] * (n // 2),
            "Survived": [0, 1] * (n // 2),
        }
    ).to_csv(raw, index=False)

    report = run_all(
        raw,
        dataset="demo",
        seed=42,
        task="classification",
        target="Survived",
        output_root=base,
    )
    return {"report": report, "root": base}


# 5/6. pipeline executa um CSV pequeno e ambos recebem o mesmo arquivo ruidoso
def test_pipeline_runs_with_shared_noisy_input(experiment):
    report = experiment["report"]
    assert report["same_noisy_input"] is True
    assert (
        report["baseline_report"]["input_noisy_path"]
        == report["mcp_report"]["input_noisy_path"]
    )


# 4. scripts salvam relatórios nos diretórios esperados
def test_reports_saved_to_expected_dirs(experiment):
    root = experiment["root"]
    expected = [
        root / "artifacts" / "reports" / "final_experiment_report.json",
        root / "artifacts" / "reports" / "baseline" / "demo_seed42.json",
        root / "artifacts" / "reports" / "mcp" / "demo_seed42.json",
        root / "artifacts" / "metrics" / "data_metrics.json",
        root / "artifacts" / "metrics" / "data_metrics.csv",
        root / "artifacts" / "metrics" / "software_metrics.csv",
        root / "artifacts" / "downstream" / "downstream_metrics.json",
    ]
    for path in expected:
        assert path.is_file(), f"esperado: {path}"


# 7. relatórios possuem scenario, dataset, seed e timestamp_utc
def test_reports_have_envelope_fields(experiment):
    report = experiment["report"]
    for sub in (
        report,
        report["noise_report"],
        report["baseline_report"],
        report["mcp_report"],
    ):
        for field in ENVELOPE_FIELDS:
            assert field in sub


# downstream rodou para os dois cenários e o relatório é serializável
def test_downstream_evaluated_for_both_scenarios(experiment):
    report = experiment["report"]
    downstream = report["downstream_metrics"]
    assert downstream["baseline"]["task"] == "classification"
    assert downstream["mcp"]["task"] == "classification"
    assert "accuracy" in downstream["baseline"]
    json.dumps(report)


# evidência acadêmica: diferença de acoplamento entre baseline e orquestrador
def test_software_metrics_capture_coupling_difference(experiment):
    software = experiment["report"]["software_metrics"]
    assert software["baseline"]["imports_tools_directly"] is True
    assert software["orchestrator_mcp"]["imports_tools_directly"] is False
