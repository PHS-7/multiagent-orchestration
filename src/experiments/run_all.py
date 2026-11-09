"""Orquestra o experimento completo por comando único.

Gera ruído -> executa baseline -> executa MCP+LangGraph -> coleta métricas de
dados -> avalia downstream -> coleta métricas de software -> relatório final.

Baseline e MCP recebem EXATAMENTE o mesmo dataset ruidoso e a mesma semente;
o downstream usa a mesma partição (mesmo ``random_state=seed``).

Uso:
    poetry run python -m src.experiments.run_all --dataset titanic --seed 42
"""

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

from src.common.audit import utc_timestamp
from src.experiments.collect_data_metrics import (
    collect_data_metrics,
    dataset_metrics,
    save_data_metrics,
    save_data_metrics_run,
)
from src.experiments.collect_software_metrics import (
    collect_software_metrics,
    save_software_metrics,
)
from src.experiments.evaluate_downstream import (
    evaluate_scenarios,
    save_downstream,
    save_downstream_run,
)
from src.experiments.generate_noise import generate_noise
from src.experiments.run_baseline import run_baseline
from src.experiments.run_mcp_architecture import DEFAULT_PLAN_PATH, run_mcp

REPO_ROOT = Path(__file__).resolve().parents[2]

# Datasets conhecidos (metadados); os CSVs brutos não são versionados.
DATASETS = {
    "titanic": {"task": "classification", "target": "Survived"},
    "california": {"task": "regression", "target": "MedHouseVal"},
}


def _existing_run_outputs(tag: str, root: Path) -> list[Path]:
    """Lista as saídas por execução já presentes para um ``tag`` dataset/seed."""
    candidates = [
        root / "artifacts" / "reports" / "baseline" / f"{tag}.json",
        root / "artifacts" / "reports" / "mcp" / f"{tag}.json",
        root / "artifacts" / "metrics" / "runs" / f"{tag}_data_metrics.csv",
        root / "artifacts" / "downstream" / "runs" / f"{tag}_downstream_metrics.csv",
    ]
    return [path for path in candidates if path.is_file()]


def _cleanup_run_outputs(tag: str, root: Path, *, remove_noisy: bool) -> None:
    """Remove as saídas anteriores desta seed (a "limpeza manual" automatizada).

    Necessário porque os escritores de CSV processado (via servidores/orquestrador
    MCP) recusam sobrescrever por padrão; em vez de exigir ``rm`` manual, o
    ``--overwrite`` apaga os artefatos da seed antes de reexecutar.
    """
    files = [
        root / "artifacts" / "reports" / "baseline" / f"{tag}.json",
        root / "artifacts" / "reports" / "mcp" / f"{tag}.json",
        root / "artifacts" / "metrics" / "runs" / f"{tag}_data_metrics.csv",
        root / "artifacts" / "downstream" / "runs" / f"{tag}_downstream_metrics.csv",
    ]
    if remove_noisy:
        files.append(root / "datasets" / "noisy" / f"{tag}.csv")
    for path in files:
        path.unlink(missing_ok=True)
    for processed in (
        root / "datasets" / "processed" / "baseline" / tag,
        root / "datasets" / "processed" / "mcp" / tag,
    ):
        if processed.is_dir():
            shutil.rmtree(processed)


def _reused_noise_report(
    input_path: str | Path, noisy_path: Path, *, seed: int, dataset: str
) -> dict[str, Any]:
    """Relatório auditável para um dataset ruidoso reaproveitado do disco.

    Não há os contadores de injeção da geração original; os valores são
    recomputados a partir dos arquivos e a flag ``reused`` torna isso explícito.
    """
    raw = dataset_metrics(input_path)
    noisy = dataset_metrics(noisy_path)
    return {
        "scenario": "generate_noise",
        "dataset": dataset,
        "seed": seed,
        "timestamp_utc": utc_timestamp(),
        "input_path": str(input_path),
        "output_path": str(noisy_path),
        "reused": True,
        "rows_before": raw["n_rows"],
        "rows_after": noisy["n_rows"],
        "duplicates_present": noisy["n_duplicates"],
        "total_missing_present": int(sum(noisy["missing_values"].values())),
    }


def run_all(
    input_path: str | Path,
    *,
    dataset: str,
    seed: int,
    task: str,
    target: str,
    output_root: str | Path | None = None,
    human_decision: str = "approve",
    overwrite: bool = False,
    reuse_existing_noisy: bool = False,
    plan_path: str | Path = DEFAULT_PLAN_PATH,
) -> dict[str, Any]:
    """Executa o pipeline experimental completo e devolve o relatório agregado.

    ``overwrite``: se ``False`` (padrão) e já houver saídas desta seed, levanta
    ``FileExistsError`` em vez de sobrescrever — evita limpeza manual e mistura
    acidental de execuções. Passe ``True`` para repetir o experimento.

    ``reuse_existing_noisy``: se ``True`` e o dataset ruidoso desta seed já
    existir, reaproveita-o em vez de regenerá-lo (mantém o insumo idêntico
    entre repetições e poupa tempo).

    ``plan_path``: plano declarativo executado pelo orquestrador MCP (padrão:
    ``configs/pipelines/default.json``). O baseline não usa plano.
    """
    raw_input = Path(input_path)
    if not raw_input.is_file():
        raise FileNotFoundError(
            f"Dataset bruto não encontrado: {raw_input}\n"
            "Prepare os dados brutos com:\n"
            "  poetry run python -m src.experiments.prepare_raw_datasets\n"
            "ou informe um CSV existente via --input <CAMINHO_CSV>."
        )
    root = Path(output_root or REPO_ROOT)
    tag = f"{dataset}_seed{seed}"
    run_ts = utc_timestamp()
    noisy_path = root / "datasets" / "noisy" / f"{tag}.csv"
    noisy_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_dir = root / "artifacts" / "metrics"
    downstream_dir = root / "artifacts" / "downstream"
    metrics_runs_dir = metrics_dir / "runs"
    downstream_runs_dir = downstream_dir / "runs"

    existing = _existing_run_outputs(tag, root)
    if existing and not overwrite:
        listing = "\n".join(f"  - {path}" for path in existing)
        raise FileExistsError(
            f"Já existem saídas para {tag}:\n{listing}\n"
            "Use --overwrite para sobrescrever (ou --reuse-existing-noisy "
            "para reaproveitar o ruído)."
        )

    reused_noisy = reuse_existing_noisy and noisy_path.is_file()
    if overwrite:
        _cleanup_run_outputs(tag, root, remove_noisy=not reused_noisy)

    if reused_noisy:
        noise_report = _reused_noise_report(
            input_path, noisy_path, seed=seed, dataset=dataset
        )
    else:
        noise_report = generate_noise(
            input_path, noisy_path, seed=seed, dataset=dataset, protected_columns=[target]
        )
    baseline_report = run_baseline(
        noisy_path,
        root / "datasets" / "processed" / "baseline" / tag,
        root / "artifacts" / "reports" / "baseline",
        dataset=dataset,
        seed=seed,
    )
    mcp_report = run_mcp(
        noisy_path,
        root / "datasets" / "processed" / "mcp" / tag,
        root / "artifacts" / "reports" / "mcp",
        dataset=dataset,
        seed=seed,
        human_decision=human_decision,
        plan_path=plan_path,
    )

    data_metrics = collect_data_metrics(
        {
            "raw": str(input_path),
            "noisy": str(noisy_path),
            "baseline": baseline_report["processed_path"],
            "mcp": mcp_report["processed_path"],
        }
    )
    save_data_metrics(
        data_metrics, metrics_dir / "data_metrics.csv", metrics_dir / "data_metrics.json"
    )
    save_data_metrics_run(
        data_metrics,
        metrics_runs_dir / f"{tag}_data_metrics.csv",
        dataset=dataset,
        seed=seed,
        timestamp_utc=run_ts,
    )

    downstream = evaluate_scenarios(
        {
            "baseline": baseline_report["processed_path"],
            "mcp": mcp_report["processed_path"],
        },
        target=target,
        task=task,
        seed=seed,
    )
    save_downstream(
        downstream,
        downstream_dir / "downstream_metrics.csv",
        downstream_dir / "downstream_metrics.json",
    )
    save_downstream_run(
        downstream,
        downstream_runs_dir / f"{tag}_downstream_metrics.csv",
        dataset=dataset,
        seed=seed,
        timestamp_utc=run_ts,
    )

    software = collect_software_metrics(REPO_ROOT)
    save_software_metrics(
        software,
        metrics_dir / "software_metrics.csv",
        metrics_dir / "software_metrics.json",
    )

    final = {
        "scenario": "experiment",
        "dataset": dataset,
        "seed": seed,
        "timestamp_utc": run_ts,
        "task": task,
        "target": target,
        "reused_noisy": reused_noisy,
        "same_noisy_input": baseline_report["input_noisy_path"]
        == mcp_report["input_noisy_path"],
        "noise_report": noise_report,
        "baseline_report": baseline_report,
        "mcp_report": mcp_report,
        "data_metrics": data_metrics,
        "downstream_metrics": downstream,
        "software_metrics": software,
    }
    final_path = root / "artifacts" / "reports" / "final_experiment_report.json"
    final_path.parent.mkdir(parents=True, exist_ok=True)
    final_path.write_text(
        json.dumps(final, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return final


def _rebuild_one_seed(
    baseline_report: dict[str, Any],
    mcp_report: dict[str, Any],
    *,
    root: Path,
) -> dict[str, Path | None]:
    """Reconstrói os arquivos por execução de uma seed a partir dos relatórios.

    Os relatórios por seed armazenam apenas caminhos (não os valores das
    métricas); por isso a reconstrução exige que raw/noisy/processados ainda
    existam em disco. Retorna ``None`` para o eixo cujos insumos faltarem.
    """
    dataset = baseline_report["dataset"]
    seed = baseline_report["seed"]
    tag = f"{dataset}_seed{seed}"
    meta = DATASETS.get(dataset, {})
    target, task = meta.get("target"), meta.get("task")
    timestamp = baseline_report.get("timestamp_utc") or utc_timestamp()

    sources = {
        "raw": str(root / "datasets" / "raw" / f"{dataset}.csv"),
        "noisy": baseline_report["input_noisy_path"],
        "baseline": baseline_report["processed_path"],
        "mcp": mcp_report["processed_path"],
    }
    written: dict[str, Path | None] = {"data": None, "downstream": None}

    if all(Path(p).is_file() for p in sources.values()):
        data_metrics = collect_data_metrics(sources)
        data_csv = root / "artifacts" / "metrics" / "runs" / f"{tag}_data_metrics.csv"
        save_data_metrics_run(
            data_metrics, data_csv, dataset=dataset, seed=seed, timestamp_utc=timestamp
        )
        written["data"] = data_csv

    processed = {
        "baseline": baseline_report["processed_path"],
        "mcp": mcp_report["processed_path"],
    }
    if target and task and all(Path(p).is_file() for p in processed.values()):
        downstream = evaluate_scenarios(processed, target=target, task=task, seed=seed)
        ds_csv = root / "artifacts" / "downstream" / "runs" / f"{tag}_downstream_metrics.csv"
        save_downstream_run(
            downstream, ds_csv, dataset=dataset, seed=seed, timestamp_utc=timestamp
        )
        written["downstream"] = ds_csv

    return written


def rebuild_runs_from_reports(
    output_root: str | Path | None = None,
) -> dict[str, list[Path]]:
    """Reconstrói os CSVs por execução a partir dos relatórios JSON existentes.

    Pareia ``artifacts/reports/baseline/*.json`` com o homônimo em ``mcp/`` e
    recomputa métricas de dados e downstream a partir dos datasets em disco.

    Limitação: como os relatórios por seed guardam só caminhos, seeds cujos
    datasets foram removidos não podem ser reconstruídas e exigem rerun do
    experimento (``run_all``). Tais seeds são puladas e listadas em ``skipped``.
    """
    root = Path(output_root or REPO_ROOT)
    baseline_dir = root / "artifacts" / "reports" / "baseline"
    mcp_dir = root / "artifacts" / "reports" / "mcp"
    written: dict[str, list[Path]] = {"data": [], "downstream": [], "skipped": []}
    if not baseline_dir.is_dir():
        return written

    for baseline_path in sorted(baseline_dir.glob("*.json")):
        mcp_path = mcp_dir / baseline_path.name
        if not mcp_path.is_file():
            written["skipped"].append(baseline_path)
            continue
        baseline_report = json.loads(baseline_path.read_text(encoding="utf-8"))
        mcp_report = json.loads(mcp_path.read_text(encoding="utf-8"))
        result = _rebuild_one_seed(baseline_report, mcp_report, root=root)
        if result["data"]:
            written["data"].append(result["data"])
        if result["downstream"]:
            written["downstream"].append(result["downstream"])
        if not result["data"] and not result["downstream"]:
            written["skipped"].append(baseline_path)
    return written


def _resolve_dataset_args(
    args: argparse.Namespace,
) -> tuple[str, str | None, str | None]:
    """Resolve (input_path, target, task) a partir dos args e do registro."""
    meta = DATASETS.get(args.dataset, {})
    target = args.target or meta.get("target")
    task = args.task or meta.get("task")
    default_input = str(REPO_ROOT / "datasets" / "raw" / f"{args.dataset}.csv")
    return (args.input or default_input), target, task


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Experimento baseline vs MCP+LangGraph")
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--input", default=None, help="CSV bruto (sobrescreve o padrão)")
    parser.add_argument("--target", default=None)
    parser.add_argument("--task", default=None, choices=["classification", "regression"])
    parser.add_argument("--output-dir", default=None, help="raiz de saída (padrão: repo)")
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="reconstrói os CSVs por execução a partir dos relatórios JSON existentes",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="sobrescreve saídas já existentes desta seed (evita limpeza manual)",
    )
    parser.add_argument(
        "--reuse-existing-noisy",
        action="store_true",
        help="reaproveita o dataset ruidoso já gerado para esta seed, se existir",
    )
    parser.add_argument(
        "--plan",
        default=str(DEFAULT_PLAN_PATH),
        help="plano declarativo (JSON) do orquestrador MCP",
    )
    args = parser.parse_args(argv)

    if args.rebuild:
        written = rebuild_runs_from_reports(output_root=args.output_dir)
        print(
            json.dumps(
                {
                    "status": "rebuilt",
                    "data_files": len(written["data"]),
                    "downstream_files": len(written["downstream"]),
                    "skipped": len(written["skipped"]),
                }
            )
        )
        return

    if not args.dataset:
        parser.error("informe --dataset (ou use --rebuild)")

    input_path, target, task = _resolve_dataset_args(args)
    if not target or not task:
        parser.error("informe --target e --task (ou use um dataset conhecido)")

    report = run_all(
        input_path,
        dataset=args.dataset,
        seed=args.seed,
        task=task,
        target=target,
        output_root=args.output_dir,
        overwrite=args.overwrite,
        reuse_existing_noisy=args.reuse_existing_noisy,
        plan_path=args.plan,
    )
    print(
        json.dumps(
            {
                "status": "done",
                "same_noisy_input": report["same_noisy_input"],
                "reused_noisy": report["reused_noisy"],
            }
        )
    )


if __name__ == "__main__":
    main()
