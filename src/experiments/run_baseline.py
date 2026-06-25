"""Executa o cenário BASELINE (stateless acoplado) sobre o dataset ruidoso.

Chama :func:`src.baseline.stateless_pipeline.run_stateless_baseline` (que importa
``tools.py`` diretamente — acoplamento proposital) e registra um relatório
auditável com cenário, dataset, semente, timestamp e operações executadas.
"""

import json
from pathlib import Path
from typing import Any

from src.baseline.stateless_pipeline import run_stateless_baseline
from src.common.audit import utc_timestamp


def run_baseline(
    noisy_path: str | Path,
    processed_dir: str | Path,
    report_dir: str | Path,
    *,
    dataset: str,
    seed: int,
) -> dict[str, Any]:
    """Roda o baseline e devolve o relatório do cenário."""
    Path(processed_dir).mkdir(parents=True, exist_ok=True)
    aggregate = run_stateless_baseline(noisy_path, processed_dir)

    report = {
        "scenario": "baseline",
        "dataset": dataset,
        "seed": seed,
        "timestamp_utc": utc_timestamp(),
        "input_noisy_path": str(noisy_path),
        "processed_path": aggregate["output_path"],
        "operations": aggregate["details"]["operations"],
        "status": aggregate["status"],
        "pipeline_report": aggregate,
    }

    report_path = Path(report_dir) / f"{dataset}_seed{seed}.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report
