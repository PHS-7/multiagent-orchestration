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
from pathlib import Path
from typing import Any

from src.common.audit import utc_timestamp
from src.experiments.collect_data_metrics import collect_data_metrics, save_data_metrics
from src.experiments.collect_software_metrics import (
    collect_software_metrics,
    save_software_metrics,
)
from src.experiments.evaluate_downstream import evaluate_scenarios, save_downstream
from src.experiments.generate_noise import generate_noise
from src.experiments.run_baseline import run_baseline
from src.experiments.run_mcp_architecture import run_mcp

REPO_ROOT = Path(__file__).resolve().parents[2]

# Datasets conhecidos (metadados); os CSVs brutos não são versionados.
DATASETS = {
    "titanic": {"task": "classification", "target": "Survived"},
    "california": {"task": "regression", "target": "MedHouseVal"},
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
) -> dict[str, Any]:
    """Executa o pipeline experimental completo e devolve o relatório agregado."""
    root = Path(output_root or REPO_ROOT)
    tag = f"{dataset}_seed{seed}"
    noisy_path = root / "datasets" / "noisy" / f"{tag}.csv"
    noisy_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_dir = root / "artifacts" / "metrics"
    downstream_dir = root / "artifacts" / "downstream"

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
        "timestamp_utc": utc_timestamp(),
        "task": task,
        "target": target,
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
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--input", default=None, help="CSV bruto (sobrescreve o padrão)")
    parser.add_argument("--target", default=None)
    parser.add_argument("--task", default=None, choices=["classification", "regression"])
    parser.add_argument("--output-dir", default=None, help="raiz de saída (padrão: repo)")
    args = parser.parse_args(argv)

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
    )
    print(json.dumps({"status": "done", "same_noisy_input": report["same_noisy_input"]}))


if __name__ == "__main__":
    main()
