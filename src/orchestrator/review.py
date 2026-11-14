"""Ponto de revisão humana (HITL), compartilhado pelos grafos do orquestrador.

Com ``human_decision`` igual a ``approve`` ou ``reject`` a decisão é simulada
(sem pausa). Com ``pending`` o grafo pausa de fato (``interrupt``): o estado
fica no checkpoint e a execução só continua quando a resposta é fornecida na
retomada, inclusive por outro processo, se o checkpointer for durável.
"""

from typing import Any

from langgraph.types import interrupt

from src.common.audit import utc_timestamp
from src.orchestrator.state import APPROVE, PENDING, REJECT


def resolve_review(
    step_id: str, human_decision: str, payload: dict[str, Any]
) -> tuple[str, dict[str, Any]]:
    """Devolve ``(decisão, registro)`` para o ponto de revisão ``step_id``.

    ``payload`` é o que será apresentado ao revisor em caso de pausa. Uma
    resposta não reconhecida nunca é tratada como aprovação.
    """
    decision = human_decision
    review: dict[str, Any] = {"step": step_id, "mode": "simulated"}
    if decision == PENDING:
        # Pausa real: na retomada este nó é reexecutado e ``interrupt`` devolve
        # a resposta do revisor.
        answer = interrupt({"step": step_id, **payload})
        if not isinstance(answer, dict):
            answer = {"decision": answer}
        decision = str(answer.get("decision", REJECT))
        review = {
            "step": step_id,
            "mode": "interrupt",
            "reviewer": answer.get("reviewer"),
            "comment": answer.get("comment"),
        }
    if decision not in (APPROVE, REJECT):
        review["unrecognized_decision"] = decision
        decision = REJECT
    review["decision"] = decision
    review["timestamp"] = utc_timestamp()
    return decision, review
