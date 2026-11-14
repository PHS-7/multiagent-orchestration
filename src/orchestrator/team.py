"""Equipe de agentes: especificação declarativa e política de decisão.

Cada agente é descrito por um arquivo JSON com:

- ``role``: papel do agente na equipe;
- ``servers``: servidores MCP cujas ferramentas ele pode usar;
- ``observe``: ferramenta com que ele percebe o estado do dataset;
- ``rules``: regras ``condição -> ação``, em ordem de prioridade;
- ``goal`` (opcional): ferramenta e condição que verificam se o objetivo do
  agente foi atingido.

O ciclo do agente é *perceber -> decidir -> agir*: a cada iteração ele observa
o dataset corrente, a política escolhe a próxima ação e o orquestrador a
executa via MCP. O ciclo termina quando nenhuma regra se aplica.

A decisão fica atrás da interface :class:`DecisionPolicy`. Este módulo fornece
:class:`RulePolicy` (determinística, sem LLM); uma política baseada em LLM
pode implementar a mesma interface sem alterar o supervisor.

Nenhum nome de ferramenta ou de servidor aparece neste módulo: eles vêm dos
arquivos de configuração e são validados contra o catálogo descoberto.
"""

import json
import operator
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from src.orchestrator.registry import INJECTED_PARAMS, RegistryError, ToolRegistry

MEMBER_AGENT = "agent"
MEMBER_HUMAN_REVIEW = "human_review"
SELECTED = "$selected"
_CONTEXT_PREFIX = "$context."
_ATTEMPT = "$attempt"

_OPERATORS: dict[str, Callable[[Any, Any], bool]] = {
    ">": operator.gt,
    ">=": operator.ge,
    "<": operator.lt,
    "<=": operator.le,
    "==": operator.eq,
    "!=": operator.ne,
    "in": lambda left, right: left in right,
    "not_in": lambda left, right: left not in right,
}


class TeamError(ValueError):
    """Especificação de equipe ou de agente malformada."""


# ------------------------------------------------------------ especificação


@dataclass(frozen=True)
class AgentSpec:
    name: str
    role: str
    servers: tuple[str, ...]
    observe: dict[str, Any]
    rules: tuple[dict[str, Any], ...]
    goal: dict[str, Any] | None = None

    def to_state(self) -> dict[str, Any]:
        return {
            "type": MEMBER_AGENT,
            "name": self.name,
            "role": self.role,
            "servers": list(self.servers),
            "observe": self.observe,
            "rules": list(self.rules),
            "goal": self.goal,
        }


@dataclass(frozen=True)
class TeamSpec:
    name: str
    members: tuple[dict[str, Any], ...]
    max_attempts: int = 2
    context: dict[str, Any] = field(default_factory=dict)
    description: str | None = None

    @property
    def agents(self) -> list[dict[str, Any]]:
        return [m for m in self.members if m["type"] == MEMBER_AGENT]


def load_agent(path: str | Path) -> AgentSpec:
    """Lê e valida estruturalmente a especificação de um agente."""
    agent_path = Path(path)
    raw = _read_json(agent_path)
    return agent_from_dict(raw, default_name=agent_path.stem)


def agent_from_dict(raw: Any, *, default_name: str = "agente") -> AgentSpec:
    if not isinstance(raw, dict):
        raise TeamError("o agente deve ser um objeto JSON")
    name = str(raw.get("name") or default_name)
    servers = raw.get("servers")
    if not isinstance(servers, list) or not servers:
        raise TeamError(f"agente '{name}': 'servers' deve listar ao menos um servidor")
    observe = raw.get("observe")
    if not isinstance(observe, dict) or not observe.get("tool"):
        raise TeamError(f"agente '{name}': 'observe.tool' é obrigatório")
    rules = raw.get("rules")
    if not isinstance(rules, list) or not rules:
        raise TeamError(f"agente '{name}': 'rules' deve ter ao menos uma regra")
    parsed = tuple(_parse_rule(name, index, rule) for index, rule in enumerate(rules))
    ids = [rule["id"] for rule in parsed]
    if len(set(ids)) != len(ids):
        raise TeamError(f"agente '{name}': ids de regra repetidos")
    goal = raw.get("goal")
    if goal is not None:
        if not isinstance(goal, dict) or not goal.get("tool") or "expect" not in goal:
            raise TeamError(f"agente '{name}': 'goal' exige 'tool' e 'expect'")
        _check_condition(f"agente '{name}', goal", goal["expect"], key="field")
    return AgentSpec(
        name=name,
        role=str(raw.get("role", "")),
        servers=tuple(str(server) for server in servers),
        observe={"tool": observe["tool"], "args": dict(observe.get("args", {}))},
        rules=parsed,
        goal=goal,
    )


def _parse_rule(agent: str, index: int, rule: Any) -> dict[str, Any]:
    where = f"agente '{agent}', regra {index + 1}"
    if not isinstance(rule, dict) or not rule.get("id"):
        raise TeamError(f"{where}: 'id' é obrigatório")
    action = rule.get("action")
    if not isinstance(action, dict) or not action.get("tool"):
        raise TeamError(f"{where}: 'action.tool' é obrigatório")
    when = rule.get("when", [])
    if not isinstance(when, list):
        raise TeamError(f"{where}: 'when' deve ser uma lista de condições")
    for condition in when:
        _check_condition(where, condition, key="metric")
    select = rule.get("select")
    if select is not None:
        if not isinstance(select, dict) or not select.get("from"):
            raise TeamError(f"{where}: 'select.from' é obrigatório")
        for condition in select.get("where", []):
            _check_condition(where, condition, key="field")
    if not when and select is None:
        raise TeamError(f"{where}: informe 'when' e/ou 'select'")
    return {
        "id": str(rule["id"]),
        "when": when,
        "select": select,
        "action": {
            "tool": action["tool"],
            "server": action.get("server"),
            "args": dict(action.get("args", {})),
        },
        "rationale": str(rule.get("rationale", "")),
    }


def _check_condition(where: str, condition: Any, *, key: str) -> None:
    if not isinstance(condition, dict) or key not in condition:
        raise TeamError(f"{where}: condição exige '{key}'")
    if condition.get("op") not in _OPERATORS:
        raise TeamError(f"{where}: operador inválido (use {sorted(_OPERATORS)})")
    if "value" not in condition:
        raise TeamError(f"{where}: condição exige 'value'")


def load_team(path: str | Path) -> TeamSpec:
    """Lê uma equipe; caminhos de agentes são relativos ao arquivo da equipe."""
    team_path = Path(path)
    raw = _read_json(team_path)
    if not isinstance(raw, dict) or not isinstance(raw.get("members"), list):
        raise TeamError("a equipe deve ser um objeto com a lista 'members'")
    members: list[dict[str, Any]] = []
    for index, item in enumerate(raw["members"]):
        where = f"membro {index + 1}"
        if not isinstance(item, dict):
            raise TeamError(f"{where}: deve ser um objeto")
        if item.get("type") == MEMBER_HUMAN_REVIEW:
            members.append(
                {"type": MEMBER_HUMAN_REVIEW, "id": str(item.get("id", MEMBER_HUMAN_REVIEW))}
            )
        elif item.get("agent"):
            members.append(load_agent(team_path.parent / item["agent"]).to_state())
        else:
            raise TeamError(f"{where}: informe 'agent' ou type='{MEMBER_HUMAN_REVIEW}'")
    names = [m["name"] for m in members if m["type"] == MEMBER_AGENT]
    if not names:
        raise TeamError("a equipe não possui agentes")
    if len(set(names)) != len(names):
        raise TeamError("a equipe possui agentes com nomes repetidos")
    return TeamSpec(
        name=str(raw.get("name") or team_path.stem),
        members=tuple(members),
        max_attempts=int(raw.get("max_attempts", 2)),
        context=dict(raw.get("context", {})),
        description=raw.get("description"),
    )


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise TeamError(f"{path}: JSON inválido ({exc})") from exc


# ------------------------------------------------------ validação x catálogo


def validate_team(team: TeamSpec, registry: ToolRegistry) -> list[str]:
    """Confere cada agente contra as ferramentas descobertas; devolve erros."""
    errors: list[str] = []
    for agent in team.agents:
        prefix = f"agente '{agent['name']}'"
        references = [("observe", agent["observe"]["tool"], None, agent["observe"]["args"])]
        if agent["goal"]:
            references.append(
                ("goal", agent["goal"]["tool"], None, agent["goal"].get("args", {}))
            )
        for rule in agent["rules"]:
            action = rule["action"]
            references.append(
                (f"regra '{rule['id']}'", action["tool"], action["server"], action["args"])
            )
        for where, tool, server, args in references:
            errors.extend(
                f"{prefix}, {where}: {msg}"
                for msg in _tool_errors(agent, tool, server, args, registry)
            )
    return errors


def _tool_errors(
    agent: dict[str, Any],
    tool: str,
    server: str | None,
    args: dict[str, Any],
    registry: ToolRegistry,
) -> list[str]:
    try:
        binding = resolve_for_agent(agent, tool, server, registry)
    except RegistryError as exc:
        return [str(exc)]
    errors = []
    injected = sorted(set(args) & INJECTED_PARAMS)
    if injected:
        errors.append(f"parâmetros {injected} são preenchidos pelo orquestrador")
    unknown = sorted(set(args) - binding.parameters)
    if unknown:
        errors.append(f"argumentos desconhecidos {unknown} para '{tool}'")
    return errors


def resolve_for_agent(
    agent: dict[str, Any], tool: str, server: str | None, registry: ToolRegistry
) -> Any:
    """Resolve a ferramenta dentro dos servidores permitidos ao agente."""
    allowed = agent["servers"]
    if server is not None:
        if server not in allowed:
            raise RegistryError(
                f"servidor '{server}' não está entre os permitidos ({allowed})"
            )
        return registry.resolve(tool, server)
    found = []
    for candidate in allowed:
        try:
            found.append(registry.resolve(tool, candidate))
        except RegistryError:
            continue
    if not found:
        raise RegistryError(
            f"ferramenta '{tool}' não encontrada nos servidores permitidos ({allowed})"
        )
    if len(found) > 1:
        raise RegistryError(f"ferramenta '{tool}' é ambígua entre {allowed}; informe 'server'")
    return found[0]


# ------------------------------------------------------------------ decisão


class DecisionPolicy(Protocol):
    """Escolhe a próxima ação de um agente a partir do que ele observou."""

    def decide(
        self,
        agent: dict[str, Any],
        observation: dict[str, Any],
        fired: Sequence[str],
        context: dict[str, Any],
    ) -> dict[str, Any] | None:
        """Devolve a decisão (regra, ferramenta, argumentos) ou ``None``."""


class RulePolicy:
    """Política determinística: aplica a primeira regra cuja condição vale.

    Cada regra dispara no máximo uma vez por ativação do agente, o que limita
    o número de iterações ao número de regras.
    """

    def decide(
        self,
        agent: dict[str, Any],
        observation: dict[str, Any],
        fired: Sequence[str],
        context: dict[str, Any],
    ) -> dict[str, Any] | None:
        for rule in agent["rules"]:
            if rule["id"] in fired:
                continue
            if not all(_holds(observation, cond, "metric", context) for cond in rule["when"]):
                continue
            selected: list[str] | None = None
            if rule["select"] is not None:
                selected = select_columns(observation, rule["select"], context)
                if not selected:
                    continue
            action = rule["action"]
            return {
                "rule": rule["id"],
                "tool": action["tool"],
                "server": action["server"],
                "args": _resolve_args(action["args"], selected, context),
                "selected": selected,
                "rationale": rule["rationale"],
            }
        return None


def select_columns(
    observation: dict[str, Any], select: dict[str, Any], context: dict[str, Any]
) -> list[str]:
    """Colunas do perfil que satisfazem todas as condições da seleção."""
    table = lookup(observation, select["from"])
    if not isinstance(table, dict):
        return []
    excluded = _resolve_value(select.get("exclude", []), context) or []
    return [
        name
        for name, entry in table.items()
        if name not in excluded
        and isinstance(entry, dict)
        and all(_holds(entry, cond, "field", context) for cond in select.get("where", []))
    ]


def evaluate_expectation(
    report: dict[str, Any], expect: dict[str, Any], context: dict[str, Any]
) -> bool:
    """Verifica a condição de objetivo sobre o relatório da ferramenta."""
    return _holds(report, expect, "field", context)


def lookup(data: Any, path: str) -> Any:
    """Navega por um caminho com pontos (``details.n_duplicates``)."""
    current = data
    for part in path.split("."):
        if not isinstance(current, dict) or part not in current:
            return None
        current = current[part]
    return current


def _holds(
    data: dict[str, Any], condition: dict[str, Any], key: str, context: dict[str, Any]
) -> bool:
    name = condition[key]
    left = context.get("attempt") if name == _ATTEMPT else lookup(data, name)
    right = _resolve_value(condition["value"], context)
    if left is None or right is None:
        return False  # medida indefinida nunca satisfaz uma condição
    try:
        return bool(_OPERATORS[condition["op"]](left, right))
    except TypeError:
        return False


def _resolve_value(value: Any, context: dict[str, Any]) -> Any:
    if isinstance(value, str) and value.startswith(_CONTEXT_PREFIX):
        return context.get(value[len(_CONTEXT_PREFIX):])
    return value


def _resolve_args(
    args: dict[str, Any], selected: list[str] | None, context: dict[str, Any]
) -> dict[str, Any]:
    resolved = {}
    for key, value in args.items():
        if value == SELECTED:
            resolved[key] = list(selected or [])
        else:
            resolved[key] = _resolve_value(value, context)
    return resolved
