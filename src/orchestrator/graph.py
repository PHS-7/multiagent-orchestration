"""Orquestrador stateful da arquitetura proposta (LangGraph).

O grafo é genérico: executa um plano declarativo (:mod:`src.orchestrator.plan`)
sobre ferramentas descobertas dinamicamente nos servidores MCP conectados
(:mod:`src.orchestrator.registry`). Nenhum nome de ferramenta ou de servidor
aparece neste módulo — adicionar, substituir ou reordenar etapas é feito no
plano e na configuração de servidores, sem alterar o orquestrador. Ele também
não importa nada de ``src.servers``: toda chamada passa pelo cliente MCP.

Fluxo::

    START -> validate_plan -> execute_step (repetido por passo do plano)
          -> human_review (onde o plano indicar) -> ... -> finalize -> END

- ``validate_plan``: confere o plano contra o catálogo descoberto; um plano
  inválido falha antes de qualquer ferramenta ser executada;
- ``execute_step``: executa o passo ``step_index`` via cliente MCP, injetando
  ``input_path``/``output_path`` conforme o contrato de ferramentas de dataset;
- ``human_review``: ponto HITL. Com ``human_decision`` igual a ``approve`` ou
  ``reject`` a decisão é simulada (sem pausa); com ``pending`` o grafo pausa de
  fato (``interrupt``), o estado fica no checkpoint e a execução só continua
  quando a decisão é fornecida na retomada — inclusive por outro processo, se
  o checkpointer for durável. Aprovação segue o plano; rejeição encerra de
  forma controlada. Toda decisão é registrada em ``human_reviews``;
- ``finalize``: agrega o resultado e define ``final_dataset_path``.

Determinístico e sem LLM. Erros das ferramentas MCP são capturados,
registrados em ``errors`` e refletidos em ``status`` (sem ocultação).
"""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from src.common.audit import utc_timestamp
from src.orchestrator.checkpoints import build_checkpointer
from src.orchestrator.mcp_client import MCPClientError, MCPToolClient
from src.orchestrator.plan import STEP_HUMAN_REVIEW, PipelinePlan, validate_plan
from src.orchestrator.registry import INPUT_PARAM, OUTPUT_PARAM, ToolRegistry
from src.orchestrator.state import (
    APPROVE,
    PENDING,
    REJECT,
    STATUS_AWAITING_REVIEW,
    STATUS_COMPLETED,
    STATUS_FAILED,
    STATUS_REJECTED,
    STATUS_RUNNING,
    PreprocessingState,
    initial_state,
)

NODE_VALIDATE = "validate_plan"
NODE_EXECUTE = "execute_step"
NODE_REVIEW = "human_review"
NODE_FINALIZE = "finalize"

# Super-passos além dos passos do plano (validate_plan, finalize e folga), para
# que planos longos não esbarrem no recursion_limit padrão do LangGraph.
_RECURSION_MARGIN = 10


async def _safe_tool_call(
    client: MCPToolClient, tool: str, arguments: dict[str, Any]
) -> tuple[dict[str, Any] | None, str | None]:
    """Chama uma ferramenta MCP devolvendo (relatório, mensagem_de_erro)."""
    try:
        return await client.call_tool(tool, arguments), None
    except MCPClientError as exc:
        return None, str(exc)


class PreprocessingOrchestrator:
    """Constrói o grafo LangGraph que executa um plano sobre ferramentas MCP."""

    def __init__(self, registry: ToolRegistry, plan: PipelinePlan) -> None:
        self._registry = registry
        self._plan = plan

    def build(self, *, checkpointer: Any = None) -> Any:
        """Monta e compila o grafo com checkpointer (stateful)."""
        graph = StateGraph(PreprocessingState)
        graph.add_node(NODE_VALIDATE, self._validate_plan)
        graph.add_node(NODE_EXECUTE, self._execute_step)
        graph.add_node(NODE_REVIEW, self._human_review)
        graph.add_node(NODE_FINALIZE, self._finalize)

        routes = {node: node for node in (NODE_EXECUTE, NODE_REVIEW, NODE_FINALIZE)}
        graph.add_edge(START, NODE_VALIDATE)
        for node in (NODE_VALIDATE, NODE_EXECUTE, NODE_REVIEW):
            graph.add_conditional_edges(node, self._route, routes)
        graph.add_edge(NODE_FINALIZE, END)
        return graph.compile(checkpointer=checkpointer or build_checkpointer())

    # ------------------------------------------------------------- roteamento

    def _route(self, state: PreprocessingState) -> str:
        """Próximo nó: encerra em falha/rejeição/fim do plano; senão o passo."""
        if state.get("status") in (STATUS_FAILED, STATUS_REJECTED):
            return NODE_FINALIZE
        plan = state.get("plan", [])
        index = state.get("step_index", 0)
        if index >= len(plan):
            return NODE_FINALIZE
        if plan[index]["type"] == STEP_HUMAN_REVIEW:
            return NODE_REVIEW
        return NODE_EXECUTE

    # ------------------------------------------------------------------- nós

    async def _validate_plan(self, state: PreprocessingState) -> dict[str, Any]:
        update: dict[str, Any] = {
            "operations": [NODE_VALIDATE],
            "available_tools": self._registry.qualified_names(),
        }
        errors = validate_plan(self._plan, self._registry)
        if errors:
            update["errors"] = [f"{NODE_VALIDATE}: {error}" for error in errors]
            update["status"] = STATUS_FAILED
        return update

    async def _execute_step(self, state: PreprocessingState) -> dict[str, Any]:
        index = state["step_index"]
        step = state["plan"][index]
        binding = self._registry.resolve(step["tool"], step["server"])

        arguments = dict(step["args"])
        output: str | None = None
        if binding.consumes_dataset:
            arguments[INPUT_PARAM] = state["current_dataset_path"]
        if binding.produces_dataset:
            filename = step["output"] or f"{index + 1:02d}_{step['id']}.csv"
            output = str(Path(state["output_dir"]) / filename)
            arguments[OUTPUT_PARAM] = output

        report, error = await _safe_tool_call(binding.client, binding.name, arguments)
        update: dict[str, Any] = {"step_index": index + 1}
        if error:
            update["errors"] = [f"{step['id']}: {error}"]
            update["status"] = STATUS_FAILED
            return update
        update["operations"] = [binding.name]
        update["reports"] = [report]
        if output is not None:
            update["current_dataset_path"] = output
        return update

    async def _human_review(self, state: PreprocessingState) -> dict[str, Any]:
        """Ponto HITL: decisão simulada (estado) ou pausa real (``interrupt``)."""
        index = state["step_index"]
        step_id = state["plan"][index]["id"]
        decision = state.get("human_decision", APPROVE)
        review: dict[str, Any] = {"step": step_id, "mode": "simulated"}
        if decision == PENDING:
            # Pausa real: o grafo para aqui e o estado fica no checkpoint. Na
            # retomada, este nó é reexecutado e ``interrupt`` devolve a resposta.
            answer = interrupt(
                {
                    "step": step_id,
                    "question": "Aprovar a continuação do pré-processamento?",
                    "current_dataset_path": state["current_dataset_path"],
                    "operations_so_far": state.get("operations", []),
                    "last_report": (state.get("reports") or [None])[-1],
                }
            )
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
            # Resposta não reconhecida nunca é tratada como aprovação.
            review["unrecognized_decision"] = decision
            decision = REJECT
        review["decision"] = decision
        review["timestamp"] = utc_timestamp()
        update: dict[str, Any] = {
            "operations": [step_id],
            "human_approval_required": False,
            "human_decision": decision,
            "human_reviews": [review],
            "step_index": index + 1,
        }
        if decision == REJECT:
            update["status"] = STATUS_REJECTED
        return update

    async def _finalize(self, state: PreprocessingState) -> dict[str, Any]:
        """Agrega o resultado e define ``final_dataset_path``."""
        status = state.get("status", STATUS_RUNNING)
        if status == STATUS_FAILED:
            return {"operations": [NODE_FINALIZE]}
        if status == STATUS_REJECTED:
            return {
                "operations": [NODE_FINALIZE],
                "final_dataset_path": state["current_dataset_path"],
            }
        return {
            "operations": [NODE_FINALIZE],
            "final_dataset_path": state["current_dataset_path"],
            "status": STATUS_COMPLETED,
        }


async def run_orchestrator(
    clients: Sequence[MCPToolClient],
    input_path: str,
    output_dir: str,
    *,
    plan: PipelinePlan,
    human_decision: str = APPROVE,
    thread_id: str = "default",
    state_store: Any = None,
    checkpointer: Any = None,
    resume: Any = None,
) -> dict[str, Any]:
    """Descobre as ferramentas, executa o plano e devolve o estado final.

    ``clients`` são clientes MCP já conectados (qualquer quantidade de
    servidores). Cria ``output_dir`` se necessário (artefatos intermediários
    vão para lá; o dataset original nunca é sobrescrito). Se ``state_store``
    for fornecido, os snapshots de checkpoint do grafo são persistidos em
    SQLite.

    Pausa e retomada (HITL real): com ``human_decision="pending"`` a execução
    para no ponto de revisão e o retorno traz ``status`` igual a
    ``awaiting_human_review`` e a chave ``interrupts`` (o que foi apresentado
    ao revisor). Para continuar, chame novamente com o mesmo ``thread_id``, um
    ``checkpointer`` que contenha o checkpoint da pausa e ``resume`` com a
    resposta, por exemplo ``{"decision": "approve", "reviewer": "..."}``. Na
    retomada, ``input_path`` e ``human_decision`` são ignorados: o estado vem
    do checkpoint e os passos já concluídos não são reexecutados.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    registry = await ToolRegistry.discover(clients)
    app = PreprocessingOrchestrator(registry, plan).build(checkpointer=checkpointer)
    config = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": len(plan.steps) + _RECURSION_MARGIN,
    }
    graph_input: Any
    if resume is not None:
        graph_input = Command(resume=resume)
    else:
        graph_input = initial_state(
            input_path,
            str(output_path),
            plan=plan.to_state(),
            plan_name=plan.name,
            human_decision=human_decision,
        )
    final_state = dict(await app.ainvoke(graph_input, config))
    pending = final_state.pop("__interrupt__", None)
    if pending:
        final_state["status"] = STATUS_AWAITING_REVIEW
        final_state["interrupts"] = [item.value for item in pending]

    if state_store is not None:
        history = [snapshot.values for snapshot in app.get_state_history(config)]
        state_store.save_snapshots(thread_id, list(reversed(history)))

    return final_state
