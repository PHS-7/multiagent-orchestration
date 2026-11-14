"""Supervisor da equipe de agentes (LangGraph).

O supervisor coordena agentes especializados descritos em
:mod:`src.orchestrator.team`. Ele não executa transformações nem decide quais
ferramentas usar: ativa um agente por vez, verifica se o objetivo do agente
foi atingido e passa o trabalho adiante. Cada agente segue o ciclo
*perceber -> decidir -> agir* sobre as ferramentas MCP que lhe são permitidas.

Fluxo::

    START -> validate_team -> supervise
    supervise -> observe -> decide -> act -> observe ...      (ciclo do agente)
                           decide -> verify -> supervise      (sem ação pendente)
    supervise -> human_review -> supervise                    (revisão humana)
    supervise -> finalize -> END

- ``validate_team``: confere os agentes contra o catálogo descoberto;
- ``supervise``: escolhe o próximo membro da equipe e registra a passagem de
  trabalho (*handoff*);
- ``observe``: o agente ativo percebe o dataset corrente por sua ferramenta de
  observação;
- ``decide``: a política de decisão escolhe a próxima ação e a registra, com a
  justificativa, em ``decisions``;
- ``act``: a ação é executada via MCP;
- ``verify``: confere o objetivo do agente; se não foi atingido, o supervisor
  reativa o agente até ``max_attempts`` e, depois disso, encerra com falha;
- ``human_review``: ponto HITL entre agentes (pausa real ou decisão simulada).

Como cada nó é um passo do grafo, há um checkpoint após cada percepção,
decisão e ação: a execução pode ser retomada no meio do trabalho de um agente.
Nenhum nome de ferramenta, servidor ou agente aparece neste módulo.
"""

import operator
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from src.common.audit import utc_timestamp
from src.orchestrator.checkpoints import build_checkpointer
from src.orchestrator.mcp_client import MCPClientError, MCPToolClient
from src.orchestrator.registry import INPUT_PARAM, OUTPUT_PARAM, RegistryError, ToolRegistry
from src.orchestrator.review import resolve_review
from src.orchestrator.state import (
    APPROVE,
    REJECT,
    STATUS_AWAITING_REVIEW,
    STATUS_COMPLETED,
    STATUS_FAILED,
    STATUS_REJECTED,
    STATUS_RUNNING,
)
from src.orchestrator.team import (
    MEMBER_HUMAN_REVIEW,
    DecisionPolicy,
    RulePolicy,
    TeamSpec,
    evaluate_expectation,
    resolve_for_agent,
    validate_team,
)

NODE_VALIDATE = "validate_team"
NODE_SUPERVISE = "supervise"
NODE_OBSERVE = "observe"
NODE_DECIDE = "decide"
NODE_ACT = "act"
NODE_VERIFY = "verify"
NODE_REVIEW = "human_review"
NODE_FINALIZE = "finalize"
_NODES = (
    NODE_SUPERVISE,
    NODE_OBSERVE,
    NODE_DECIDE,
    NODE_ACT,
    NODE_VERIFY,
    NODE_REVIEW,
    NODE_FINALIZE,
)

# Folga de super-passos além do ciclo dos agentes (validação, handoffs, fim).
_RECURSION_MARGIN = 20


class TeamState(TypedDict, total=False):
    """Estado compartilhado entre o supervisor e os agentes."""

    input_path: str
    output_dir: str
    team_name: str
    members: list[dict[str, Any]]
    max_attempts: int
    context: dict[str, Any]
    available_tools: list[str]
    current_dataset_path: str
    final_dataset_path: str | None
    member_index: int
    attempt: int
    fired: list[str]
    observation: dict[str, Any]
    pending: dict[str, Any] | None
    step_counter: int
    route: str
    operations: Annotated[list[str], operator.add]
    reports: Annotated[list[dict[str, Any]], operator.add]
    errors: Annotated[list[str], operator.add]
    decisions: Annotated[list[dict[str, Any]], operator.add]
    handoffs: Annotated[list[dict[str, Any]], operator.add]
    human_reviews: Annotated[list[dict[str, Any]], operator.add]
    human_decision: str
    status: str


def initial_team_state(
    input_path: str,
    output_dir: str,
    team: TeamSpec,
    *,
    context: dict[str, Any] | None = None,
    human_decision: str = APPROVE,
) -> TeamState:
    return {
        "input_path": str(input_path),
        "output_dir": str(output_dir),
        "team_name": team.name,
        "members": [dict(member) for member in team.members],
        "max_attempts": team.max_attempts,
        "context": {**team.context, **(context or {})},
        "available_tools": [],
        "current_dataset_path": str(input_path),
        "final_dataset_path": None,
        "member_index": 0,
        "attempt": 1,
        "fired": [],
        "observation": {},
        "pending": None,
        "step_counter": 0,
        "route": NODE_SUPERVISE,
        "operations": [],
        "reports": [],
        "errors": [],
        "decisions": [],
        "handoffs": [],
        "human_reviews": [],
        "human_decision": human_decision,
        "status": STATUS_RUNNING,
    }


class TeamSupervisor:
    """Constrói o grafo LangGraph que coordena a equipe de agentes."""

    def __init__(
        self, registry: ToolRegistry, team: TeamSpec, policy: DecisionPolicy | None = None
    ) -> None:
        self._registry = registry
        self._team = team
        self._policy = policy or RulePolicy()

    def build(self, *, checkpointer: Any = None) -> Any:
        graph = StateGraph(TeamState)
        graph.add_node(NODE_VALIDATE, self._validate_team)
        graph.add_node(NODE_SUPERVISE, self._supervise)
        graph.add_node(NODE_OBSERVE, self._observe)
        graph.add_node(NODE_DECIDE, self._decide)
        graph.add_node(NODE_ACT, self._act)
        graph.add_node(NODE_VERIFY, self._verify)
        graph.add_node(NODE_REVIEW, self._human_review)
        graph.add_node(NODE_FINALIZE, self._finalize)

        routes = {node: node for node in _NODES}
        graph.add_edge(START, NODE_VALIDATE)
        for node in (NODE_VALIDATE, *_NODES):
            if node != NODE_FINALIZE:
                graph.add_conditional_edges(node, self._route, routes)
        graph.add_edge(NODE_FINALIZE, END)
        return graph.compile(checkpointer=checkpointer or build_checkpointer())

    @staticmethod
    def _route(state: TeamState) -> str:
        if state.get("status") in (STATUS_FAILED, STATUS_REJECTED):
            return NODE_FINALIZE
        return state["route"]

    # ---------------------------------------------------------------- auxiliares

    @staticmethod
    def _active(state: TeamState) -> dict[str, Any]:
        return state["members"][state["member_index"]]

    def _context(self, state: TeamState) -> dict[str, Any]:
        return {**state.get("context", {}), "attempt": state.get("attempt", 1)}

    async def _call(
        self, agent: dict[str, Any], tool: str, server: str | None, arguments: dict[str, Any]
    ) -> tuple[dict[str, Any] | None, str | None]:
        try:
            binding = resolve_for_agent(agent, tool, server, self._registry)
            return await binding.client.call_tool(binding.name, arguments), None
        except (MCPClientError, RegistryError) as exc:
            return None, str(exc)

    @staticmethod
    def _failure(agent: dict[str, Any], where: str, error: str) -> dict[str, Any]:
        return {"errors": [f"{agent['name']}/{where}: {error}"], "status": STATUS_FAILED}

    # ----------------------------------------------------------------------- nós

    async def _validate_team(self, state: TeamState) -> dict[str, Any]:
        update: dict[str, Any] = {
            "operations": [NODE_VALIDATE],
            "available_tools": self._registry.qualified_names(),
            "route": NODE_SUPERVISE,
        }
        errors = validate_team(self._team, self._registry)
        if errors:
            update["errors"] = [f"{NODE_VALIDATE}: {error}" for error in errors]
            update["status"] = STATUS_FAILED
        return update

    async def _supervise(self, state: TeamState) -> dict[str, Any]:
        """Escolhe o próximo membro e registra a passagem de trabalho."""
        index = state["member_index"]
        if index >= len(state["members"]):
            return {"route": NODE_FINALIZE}
        member = state["members"][index]
        if member["type"] == MEMBER_HUMAN_REVIEW:
            return {"route": NODE_REVIEW}
        handoff = {
            "to": member["name"],
            "attempt": state["attempt"],
            "dataset": state["current_dataset_path"],
            "timestamp": utc_timestamp(),
        }
        return {
            "route": NODE_OBSERVE,
            "fired": [],
            "pending": None,
            "handoffs": [handoff],
            "operations": [f"{NODE_SUPERVISE}->{member['name']}"],
        }

    async def _observe(self, state: TeamState) -> dict[str, Any]:
        agent = self._active(state)
        observe = agent["observe"]
        arguments = {**observe["args"], INPUT_PARAM: state["current_dataset_path"]}
        report, error = await self._call(agent, observe["tool"], None, arguments)
        if error or report is None:
            return self._failure(agent, "observe", error or "sem relatório")
        return {
            "observation": report,
            "reports": [report],
            "operations": [f"{agent['name']}:{observe['tool']}"],
            "route": NODE_DECIDE,
        }

    async def _decide(self, state: TeamState) -> dict[str, Any]:
        agent = self._active(state)
        decision = self._policy.decide(
            agent, state["observation"], state["fired"], self._context(state)
        )
        if decision is None:
            return {"pending": None, "route": NODE_VERIFY}
        record = {
            "agent": agent["name"],
            "attempt": state["attempt"],
            "iteration": len(state["fired"]) + 1,
            "timestamp": utc_timestamp(),
            **decision,
        }
        return {"pending": decision, "decisions": [record], "route": NODE_ACT}

    async def _act(self, state: TeamState) -> dict[str, Any]:
        agent = self._active(state)
        decision = state["pending"] or {}
        try:
            binding = resolve_for_agent(
                agent, decision["tool"], decision.get("server"), self._registry
            )
        except RegistryError as exc:
            return self._failure(agent, decision.get("rule", "act"), str(exc))

        arguments = dict(decision["args"])
        counter = state["step_counter"]
        output: str | None = None
        if binding.consumes_dataset:
            arguments[INPUT_PARAM] = state["current_dataset_path"]
        if binding.produces_dataset:
            counter += 1
            filename = f"{counter:02d}_{agent['name']}_{decision['rule']}.csv"
            output = str(Path(state["output_dir"]) / filename)
            arguments[OUTPUT_PARAM] = output

        report, error = await self._call(agent, binding.name, binding.server, arguments)
        if error or report is None:
            return self._failure(agent, decision["rule"], error or "sem relatório")
        update: dict[str, Any] = {
            "fired": [*state["fired"], decision["rule"]],
            "pending": None,
            "step_counter": counter,
            "reports": [report],
            "operations": [f"{agent['name']}:{binding.name}"],
            "route": NODE_OBSERVE,
        }
        if output is not None:
            update["current_dataset_path"] = output
        return update

    async def _verify(self, state: TeamState) -> dict[str, Any]:
        """Confere o objetivo do agente e devolve o controle ao supervisor."""
        agent = self._active(state)
        goal = agent.get("goal")
        advance = {"member_index": state["member_index"] + 1, "attempt": 1}
        if not goal:
            return {**advance, "route": NODE_SUPERVISE}

        arguments = {**goal.get("args", {}), INPUT_PARAM: state["current_dataset_path"]}
        report, error = await self._call(agent, goal["tool"], None, arguments)
        if error or report is None:
            return self._failure(agent, "goal", error or "sem relatório")
        update: dict[str, Any] = {
            "reports": [report],
            "operations": [f"{agent['name']}:{goal['tool']}"],
            "route": NODE_SUPERVISE,
        }
        if evaluate_expectation(report, goal["expect"], self._context(state)):
            return {**update, **advance}
        if state["attempt"] >= state["max_attempts"]:
            return {
                **update,
                "errors": [
                    f"{agent['name']}/goal: objetivo não atingido após "
                    f"{state['attempt']} tentativa(s)"
                ],
                "status": STATUS_FAILED,
            }
        return {**update, "attempt": state["attempt"] + 1}

    async def _human_review(self, state: TeamState) -> dict[str, Any]:
        member = self._active(state)
        decision, review = resolve_review(
            member["id"],
            state.get("human_decision", APPROVE),
            {
                "question": "Aprovar a passagem do trabalho ao próximo agente?",
                "current_dataset_path": state["current_dataset_path"],
                "decisions_so_far": state.get("decisions", []),
                "operations_so_far": state.get("operations", []),
            },
        )
        update: dict[str, Any] = {
            "operations": [member["id"]],
            "human_decision": decision,
            "human_reviews": [review],
            "member_index": state["member_index"] + 1,
            "route": NODE_SUPERVISE,
        }
        if decision == REJECT:
            update["status"] = STATUS_REJECTED
        return update

    async def _finalize(self, state: TeamState) -> dict[str, Any]:
        status = state.get("status", STATUS_RUNNING)
        if status == STATUS_FAILED:
            return {"operations": [NODE_FINALIZE]}
        update: dict[str, Any] = {
            "operations": [NODE_FINALIZE],
            "final_dataset_path": state["current_dataset_path"],
        }
        if status != STATUS_REJECTED:
            update["status"] = STATUS_COMPLETED
        return update


def _recursion_limit(team: TeamSpec) -> int:
    per_activation = sum(3 * len(agent["rules"]) + 4 for agent in team.agents)
    return per_activation * max(team.max_attempts, 1) + len(team.members) + _RECURSION_MARGIN


async def run_team(
    clients: Sequence[MCPToolClient],
    input_path: str,
    output_dir: str,
    *,
    team: TeamSpec,
    context: dict[str, Any] | None = None,
    human_decision: str = APPROVE,
    thread_id: str = "default",
    checkpointer: Any = None,
    resume: Any = None,
    policy: DecisionPolicy | None = None,
) -> dict[str, Any]:
    """Descobre as ferramentas, executa a equipe e devolve o estado final.

    ``context`` traz informações da tarefa usadas pelos agentes (por exemplo,
    ``protected_columns``). Pausa e retomada seguem o mesmo contrato de
    :func:`src.orchestrator.graph.run_orchestrator`: com
    ``human_decision="pending"`` o retorno tem ``status`` igual a
    ``awaiting_human_review``; para continuar, chame de novo com o mesmo
    ``thread_id``, um ``checkpointer`` que contenha o checkpoint e ``resume``.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    registry = await ToolRegistry.discover(clients)
    app = TeamSupervisor(registry, team, policy).build(checkpointer=checkpointer)
    config = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": _recursion_limit(team),
    }
    graph_input: Any
    if resume is not None:
        graph_input = Command(resume=resume)
    else:
        graph_input = initial_team_state(
            input_path, str(output_path), team, context=context, human_decision=human_decision
        )
    final_state = dict(await app.ainvoke(graph_input, config))
    pending = final_state.pop("__interrupt__", None)
    if pending:
        final_state["status"] = STATUS_AWAITING_REVIEW
        final_state["interrupts"] = [item.value for item in pending]
    return final_state
