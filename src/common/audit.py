"""Construção de relatórios auditáveis para operações de pré-processamento.

Cada operação relevante deve emitir um relatório serializável em JSON contendo
timestamp UTC, identificação da operação, caminhos de entrada/saída e métricas
antes/depois. Este módulo é deliberadamente independente de pandas: trabalha
apenas com tipos primitivos para permanecer trivialmente serializável.
"""

from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def utc_timestamp() -> str:
    """Retorna o instante atual em UTC no formato ISO 8601 (com offset)."""
    return datetime.now(UTC).isoformat()


def _to_str(value: str | Path | None) -> str | None:
    """Normaliza um caminho opcional para ``str`` (mantendo ``None``)."""
    return None if value is None else str(value)


def build_operation_report(
    operation: str,
    *,
    input_path: str | Path | None = None,
    output_path: str | Path | None = None,
    metrics_before: dict[str, Any] | None = None,
    metrics_after: dict[str, Any] | None = None,
    status: str = "success",
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Monta um relatório auditável de operação.

    Args:
        operation: Nome da operação executada (ex.: ``"impute_missing"``).
        input_path: Caminho do dataset de entrada, se houver.
        output_path: Caminho do dataset de saída, se houver.
        metrics_before: Métricas do dataset antes da transformação.
        metrics_after: Métricas do dataset após a transformação.
        status: Estado final da operação (``"success"`` por padrão).
        details: Informações adicionais específicas da operação.

    Returns:
        Dicionário serializável em JSON, compatível com
        :class:`src.common.schemas.OperationReport`.
    """
    return {
        "operation": operation,
        "timestamp": utc_timestamp(),
        "status": status,
        "input_path": _to_str(input_path),
        "output_path": _to_str(output_path),
        "metrics_before": metrics_before,
        "metrics_after": metrics_after,
        "details": details if details is not None else {},
    }
