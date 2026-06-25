"""Estado explícito do orquestrador LangGraph (arquitetura proposta).

O estado é stateful e acumulativo: ``operations``, ``reports`` e ``errors`` usam
o reducer ``operator.add``, de modo que cada nó devolve apenas o incremento e o
LangGraph concatena ao histórico. Os demais campos seguem a semântica padrão
(último valor vence).
"""

import operator
from typing import Annotated, Any, TypedDict

# Decisões do ponto de intervenção humana (HITL) simulado.
APPROVE = "approve"
REJECT = "reject"
PENDING = "pending"

# Estados do fluxo.
STATUS_RUNNING = "running"
STATUS_COMPLETED = "completed"
STATUS_REJECTED = "rejected_by_human"
STATUS_FAILED = "failed"


class PreprocessingState(TypedDict, total=False):
    """Estado compartilhado entre os nós do grafo de pré-processamento."""

    input_path: str
    output_dir: str
    current_dataset_path: str
    final_dataset_path: str | None
    operations: Annotated[list[str], operator.add]
    reports: Annotated[list[dict[str, Any]], operator.add]
    errors: Annotated[list[str], operator.add]
    human_approval_required: bool
    human_decision: str
    status: str


def initial_state(
    input_path: str,
    output_dir: str,
    *,
    human_decision: str = APPROVE,
    human_approval_required: bool = True,
) -> PreprocessingState:
    """Cria o estado inicial completo para uma execução do grafo."""
    return {
        "input_path": str(input_path),
        "output_dir": str(output_dir),
        "current_dataset_path": str(input_path),
        "final_dataset_path": None,
        "operations": [],
        "reports": [],
        "errors": [],
        "human_approval_required": human_approval_required,
        "human_decision": human_decision,
        "status": STATUS_RUNNING,
    }
