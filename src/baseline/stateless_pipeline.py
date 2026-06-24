"""Pipeline baseline stateless e ACOPLADO de pré-processamento.

Executa o mesmo fluxo funcional dos servidores Data Cleaner e Feature Engineer,
porém chamando as ferramentas por **importação direta** (via
:data:`src.baseline.hardcoded_tools.TOOLS`), sem MCP, sem cliente MCP e sem
LangGraph.

Stateless: é apenas uma função sequencial. Não há grafo, checkpoint nem
retomada de estado — cada passo lê o artefato do passo anterior e grava um novo
arquivo no diretório de saída, jamais sobrescrevendo o dataset original. Ao
final, agrega os relatórios das ferramentas num único relatório auditável.

Este módulo é deliberadamente independente da arquitetura proposta e não deve
se misturar com ``src/orchestrator``.
"""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from src.baseline.hardcoded_tools import TOOLS
from src.common.audit import build_operation_report


def run_stateless_baseline(
    input_path: str | Path,
    output_dir: str | Path,
    *,
    impute_strategy: str = "mean",
    impute_columns: list[str] | None = None,
    normalize_method: str = "minmax",
    normalize_columns: list[str] | None = None,
    encode_columns: list[str] | None = None,
    max_missing_fraction: float | None = None,
    expected_columns: list[str] | None = None,
    expected_dtypes: dict[str, str] | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Executa o fluxo de pré-processamento de forma stateless e acoplada.

    O dataset original (``input_path``) nunca é sobrescrito: cada transformação
    grava um artefato novo em ``output_dir``. ``validate_schema`` só roda se
    ``expected_columns`` ou ``expected_dtypes`` forem informados. Parâmetros das
    ferramentas são explícitos (sem inferência implícita).

    Returns:
        Relatório auditável agregado (dict serializável em JSON), compatível com
        :class:`src.common.schemas.OperationReport`, com a lista de operações e
        os relatórios de cada passo em ``details``.
    """
    input_path = Path(input_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dedup_path = output_dir / "01_deduplicated.csv"
    imputed_path = output_dir / "02_imputed.csv"
    normalized_path = output_dir / "03_normalized.csv"
    final_path = output_dir / "04_encoded.csv"

    reports: list[dict[str, Any]] = []

    _run_step(reports, TOOLS["profile_dataset"], input_path)
    _run_step(
        reports,
        TOOLS["remove_duplicates"],
        input_path,
        dedup_path,
        overwrite=overwrite,
    )
    _run_step(
        reports,
        TOOLS["impute_missing_values"],
        dedup_path,
        imputed_path,
        strategy=impute_strategy,
        columns=impute_columns,
        overwrite=overwrite,
    )
    _run_step(
        reports,
        TOOLS["validate_missing_values"],
        imputed_path,
        max_missing_fraction=max_missing_fraction,
    )
    _run_step(
        reports,
        TOOLS["normalize_numeric_columns"],
        imputed_path,
        normalized_path,
        method=normalize_method,
        columns=normalize_columns,
        overwrite=overwrite,
    )
    _run_step(
        reports,
        TOOLS["encode_categorical_columns"],
        normalized_path,
        final_path,
        columns=encode_columns,
        overwrite=overwrite,
    )
    if expected_columns is not None or expected_dtypes is not None:
        _run_step(
            reports,
            TOOLS["validate_schema"],
            final_path,
            expected_columns=expected_columns,
            expected_dtypes=expected_dtypes,
        )

    final_report = _build_baseline_report(input_path, final_path, output_dir, reports)
    _persist_report(output_dir, final_report)
    return final_report


def _run_step(
    reports: list[dict[str, Any]],
    func: Callable[..., dict[str, Any]],
    *args: Any,
    **kwargs: Any,
) -> dict[str, Any]:
    """Chama uma ferramenta (diretamente) e acumula seu relatório."""
    report = func(*args, **kwargs)
    reports.append(report)
    return report


def _build_baseline_report(
    input_path: Path,
    final_path: Path,
    output_dir: Path,
    reports: list[dict[str, Any]],
) -> dict[str, Any]:
    """Agrega os relatórios das ferramentas num relatório auditável final."""
    return build_operation_report(
        "stateless_baseline_pipeline",
        input_path=str(input_path),
        output_path=str(final_path),
        details={
            "architecture": "baseline-stateless-coupled",
            "stateless": True,
            "uses_mcp": False,
            "uses_langgraph": False,
            "output_dir": str(output_dir),
            "operations": [report["operation"] for report in reports],
            "step_reports": reports,
        },
    )


def _persist_report(output_dir: Path, report: dict[str, Any]) -> Path:
    """Persiste o relatório final como artefato JSON no diretório de saída."""
    report_path = output_dir / "baseline_report.json"
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report_path
