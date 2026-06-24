"""Modelos Pydantic compartilhados para relatórios auditáveis e validação.

Estes contratos de dados são reutilizados tanto pelo baseline quanto pela
arquitetura proposta. Mantê-los num único módulo evita divergência de esquema
entre os dois experimentos do TCC.
"""

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class DatasetSummary(BaseModel):
    """Resumo estrutural de um dataset (linhas, colunas, tipos e ausentes)."""

    n_rows: int = Field(..., ge=0)
    n_columns: int = Field(..., ge=0)
    columns: list[str] = Field(default_factory=list)
    dtypes: dict[str, str] = Field(default_factory=dict)
    missing_values: dict[str, int] = Field(default_factory=dict)
    memory_bytes: int | None = Field(default=None, ge=0)


class OperationReport(BaseModel):
    """Relatório auditável de uma operação de pré-processamento.

    Toda ferramenta (baseline ou servidor MCP) deve emitir um relatório
    compatível com este modelo, garantindo rastreabilidade da execução:
    qual operação rodou, quando, sobre quais arquivos e com quais métricas.
    """

    operation: str = Field(..., min_length=1)
    timestamp: datetime
    status: str = "success"
    input_path: str | None = None
    output_path: str | None = None
    metrics_before: dict[str, Any] | None = None
    metrics_after: dict[str, Any] | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class ValidationErrorReport(BaseModel):
    """Erro de validação estruturado e serializável.

    O nome difere de ``pydantic.ValidationError`` de propósito: este é um
    relatório de domínio (parte do contrato auditável), não a exceção da
    biblioteca.
    """

    field: str
    message: str
    error_type: str | None = None
    value: Any = None
