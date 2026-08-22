import json

import pandas as pd
import pytest

from src.experiments.run_all import rebuild_runs_from_reports, run_all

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
        # arquivos por execução (long/tidy), nomeados por dataset/seed
        root / "artifacts" / "metrics" / "runs" / "demo_seed42_data_metrics.csv",
        root / "artifacts" / "downstream" / "runs" / "demo_seed42_downstream_metrics.csv",
    ]
    for path in expected:
        assert path.is_file(), f"esperado: {path}"


# 11. rodar uma segunda seed não sobrescreve os arquivos por execução da primeira
def test_second_seed_does_not_overwrite_run_files(experiment):
    root = experiment["root"]
    raw = root / "raw.csv"
    run_all(
        raw,
        dataset="demo",
        seed=7,
        task="classification",
        target="Survived",
        output_root=root,
    )
    data_runs = sorted((root / "artifacts" / "metrics" / "runs").glob("*_data_metrics.csv"))
    names = {p.name for p in data_runs}
    assert "demo_seed42_data_metrics.csv" in names
    assert "demo_seed7_data_metrics.csv" in names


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


def _write_demo_raw(path):
    n = 40
    pd.DataFrame(
        {
            "f1": [float(i) for i in range(n)],
            "f2": ["a", "b"] * (n // 2),
            "Survived": [0, 1] * (n // 2),
        }
    ).to_csv(path, index=False)


def _demo_kwargs(root):
    return {
        "dataset": "demo",
        "task": "classification",
        "target": "Survived",
        "output_root": root,
    }


# --overwrite: bloqueia sobrescrita por padrão e permite com a flag
def test_overwrite_guard_blocks_then_allows(tmp_path):
    raw = tmp_path / "raw.csv"
    _write_demo_raw(raw)

    run_all(raw, seed=3, **_demo_kwargs(tmp_path))  # primeira execução: ok

    with pytest.raises(FileExistsError):
        run_all(raw, seed=3, **_demo_kwargs(tmp_path))  # repetir sem flag: bloqueado

    report = run_all(raw, seed=3, overwrite=True, **_demo_kwargs(tmp_path))
    assert report["seed"] == 3


# --reuse-existing-noisy: reaproveita o ruído e não regenera o arquivo
def test_reuse_existing_noisy_skips_regeneration(tmp_path):
    raw = tmp_path / "raw.csv"
    _write_demo_raw(raw)

    first = run_all(raw, seed=4, **_demo_kwargs(tmp_path))
    assert first["reused_noisy"] is False
    noisy = tmp_path / "datasets" / "noisy" / "demo_seed4.csv"
    assert noisy.is_file()
    mtime_before = noisy.stat().st_mtime_ns

    reused = run_all(
        raw, seed=4, overwrite=True, reuse_existing_noisy=True, **_demo_kwargs(tmp_path)
    )
    assert reused["reused_noisy"] is True
    assert reused["noise_report"]["reused"] is True
    # o arquivo ruidoso não foi reescrito (geração foi pulada)
    assert noisy.stat().st_mtime_ns == mtime_before


# --reuse-existing-noisy sem ruído prévio: gera normalmente (sem flag espúria)
def test_reuse_existing_noisy_generates_when_absent(tmp_path):
    raw = tmp_path / "raw.csv"
    _write_demo_raw(raw)

    report = run_all(
        raw, seed=5, reuse_existing_noisy=True, **_demo_kwargs(tmp_path)
    )
    assert report["reused_noisy"] is False
    assert (tmp_path / "datasets" / "noisy" / "demo_seed5.csv").is_file()


# 12. rebuild reconstrói os arquivos por execução a partir dos relatórios JSON
def test_rebuild_runs_from_reports(tmp_path):
    root = tmp_path
    raw = root / "datasets" / "raw" / "titanic.csv"
    raw.parent.mkdir(parents=True, exist_ok=True)
    n = 40
    pd.DataFrame(
        {
            "f1": [float(i) for i in range(n)],
            "f2": ["a", "b"] * (n // 2),
            "Survived": [0, 1] * (n // 2),
        }
    ).to_csv(raw, index=False)

    run_all(
        raw,
        dataset="titanic",
        seed=1,
        task="classification",
        target="Survived",
        output_root=root,
    )
    data_run = root / "artifacts" / "metrics" / "runs" / "titanic_seed1_data_metrics.csv"
    down_run = (
        root / "artifacts" / "downstream" / "runs" / "titanic_seed1_downstream_metrics.csv"
    )
    cols = ["dataset", "seed", "stage", "metric", "value"]
    original = pd.read_csv(data_run)[cols]

    # apaga os arquivos por execução e reconstrói a partir dos relatórios
    data_run.unlink()
    down_run.unlink()
    written = rebuild_runs_from_reports(output_root=root)

    assert data_run.is_file()
    assert down_run.is_file()
    assert len(written["data"]) == 1
    assert len(written["downstream"]) == 1
    # a reconstrução é determinística e reproduz os valores originais
    # (o timestamp vem do relatório, então comparamos sem essa coluna)
    pd.testing.assert_frame_equal(pd.read_csv(data_run)[cols], original)
