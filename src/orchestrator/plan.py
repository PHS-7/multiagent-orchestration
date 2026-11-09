"""Plano declarativo de pré-processamento executado pelo orquestrador.

O plano é um dado (arquivo JSON), não código: lista ordenada de passos que
referenciam ferramentas pelo nome com que são descobertas nos servidores MCP.
Trocar, reordenar ou acrescentar etapas é uma alteração de configuração — o
código do orquestrador permanece o mesmo.

Formato::

    {
      "name": "preprocessamento-padrao",
      "steps": [
        {"id": "impute", "tool": "<ferramenta>", "args": {...}, "output": "02.csv"},
        {"id": "review", "type": "human_review"}
      ]
    }

Campos de um passo ``tool``: ``tool`` (obrigatório), ``id`` (padrão: nome da
ferramenta), ``server`` (desambiguação opcional), ``args`` (argumentos além de
``input_path``/``output_path``, que são injetados) e ``output`` (nome do
arquivo gerado, para ferramentas que produzem dataset).
"""

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from src.orchestrator.registry import (
    INJECTED_PARAMS,
    RegistryError,
    ToolRegistry,
)

STEP_TOOL = "tool"
STEP_HUMAN_REVIEW = "human_review"
_STEP_TYPES = (STEP_TOOL, STEP_HUMAN_REVIEW)
_STEP_FIELDS = {"id", "type", "tool", "server", "args", "output"}


class PlanError(ValueError):
    """Plano malformado (estrutura) ou incompatível com as ferramentas."""


@dataclass(frozen=True)
class PlanStep:
    id: str
    type: str = STEP_TOOL
    tool: str | None = None
    server: str | None = None
    args: dict[str, Any] = field(default_factory=dict)
    output: str | None = None


@dataclass(frozen=True)
class PipelinePlan:
    name: str
    steps: tuple[PlanStep, ...]
    description: str | None = None

    def to_state(self) -> list[dict[str, Any]]:
        """Passos como dicts simples (serializáveis no estado/checkpoints)."""
        return [asdict(step) for step in self.steps]


# ------------------------------------------------------------------ leitura


def load_plan(path: str | Path) -> PipelinePlan:
    """Lê e valida estruturalmente um plano JSON."""
    plan_path = Path(path)
    try:
        raw = json.loads(plan_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise PlanError(f"{plan_path}: JSON inválido ({exc})") from exc
    return plan_from_dict(raw, default_name=plan_path.stem)


def plan_from_dict(raw: Any, *, default_name: str = "plano") -> PipelinePlan:
    """Constrói o plano a partir de um dict, validando a estrutura."""
    if not isinstance(raw, dict) or not isinstance(raw.get("steps"), list):
        raise PlanError("o plano deve ser um objeto com a lista 'steps'")
    if not raw["steps"]:
        raise PlanError("o plano não possui passos")
    steps = tuple(_parse_step(i, item) for i, item in enumerate(raw["steps"]))
    _check_unique_ids(steps)
    return PipelinePlan(
        name=str(raw.get("name") or default_name),
        steps=steps,
        description=raw.get("description"),
    )


def _parse_step(index: int, item: Any) -> PlanStep:
    where = f"passo {index + 1}"
    if not isinstance(item, dict):
        raise PlanError(f"{where}: deve ser um objeto")
    unknown = set(item) - _STEP_FIELDS
    if unknown:
        raise PlanError(f"{where}: campos desconhecidos {sorted(unknown)}")
    step_type = item.get("type", STEP_TOOL)
    if step_type not in _STEP_TYPES:
        raise PlanError(f"{where}: tipo '{step_type}' inválido (use {_STEP_TYPES})")
    if step_type == STEP_HUMAN_REVIEW:
        return PlanStep(id=str(item.get("id", STEP_HUMAN_REVIEW)), type=step_type)

    tool = item.get("tool")
    if not tool or not isinstance(tool, str):
        raise PlanError(f"{where}: 'tool' é obrigatório")
    args = item.get("args", {})
    if not isinstance(args, dict):
        raise PlanError(f"{where}: 'args' deve ser um objeto")
    output = item.get("output")
    if output is not None and (not output or Path(output).name != output):
        raise PlanError(f"{where}: 'output' deve ser um nome de arquivo simples")
    return PlanStep(
        id=str(item.get("id", tool)),
        tool=tool,
        server=item.get("server"),
        args=dict(args),
        output=output,
    )


def _check_unique_ids(steps: Sequence[PlanStep]) -> None:
    seen: set[str] = set()
    for step in steps:
        if step.id in seen:
            raise PlanError(f"id de passo repetido: '{step.id}' (defina 'id' distintos)")
        seen.add(step.id)


# ---------------------------------------------------- validação x ferramentas


def validate_plan(plan: PipelinePlan, registry: ToolRegistry) -> list[str]:
    """Confere o plano contra as ferramentas descobertas; devolve os erros.

    Verifica, antes de qualquer execução: existência (e não ambiguidade) de
    cada ferramenta, argumentos desconhecidos, obrigatórios ausentes, tentativa
    de informar parâmetros injetados e ``output`` em ferramenta que não gera
    dataset.
    """
    errors: list[str] = []
    for step in plan.steps:
        if step.type == STEP_TOOL:
            errors.extend(f"{step.id}: {msg}" for msg in _step_errors(step, registry))
    return errors


def _step_errors(step: PlanStep, registry: ToolRegistry) -> list[str]:
    try:
        binding = registry.resolve(step.tool or "", step.server)
    except RegistryError as exc:
        return [str(exc)]
    given = set(step.args)
    errors = []
    injected = sorted(given & INJECTED_PARAMS)
    if injected:
        errors.append(f"parâmetros {injected} são injetados pelo orquestrador")
    unknown = sorted(given - binding.parameters)
    if unknown:
        errors.append(f"argumentos desconhecidos para '{binding.name}': {unknown}")
    missing = sorted(binding.required - INJECTED_PARAMS - given)
    if missing:
        errors.append(f"argumentos obrigatórios ausentes para '{binding.name}': {missing}")
    if step.output is not None and not binding.produces_dataset:
        errors.append(f"'{binding.name}' não gera dataset; remova 'output'")
    return errors
