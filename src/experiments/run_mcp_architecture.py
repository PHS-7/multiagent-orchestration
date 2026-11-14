"""Executa o cenário MCP + LangGraph (arquitetura proposta).

Os servidores MCP vêm de ``configs/mcp_servers.json`` e as etapas do
pré-processamento de um plano declarativo (``configs/pipelines/default.json``
por padrão). As ferramentas são descobertas via protocolo MCP (stdio) e
chamadas sem importar ``tools.py``. Registra um relatório auditável com
cenário, dataset, semente, timestamp, plano, ferramentas descobertas,
operações, checkpoints persistidos e a decisão HITL simulada.
"""

import asyncio
import json
from pathlib import Path
from typing import Any

from src.common.audit import utc_timestamp
from src.orchestrator.checkpoints import SqliteStateStore
from src.orchestrator.graph import run_orchestrator
from src.orchestrator.plan import load_plan
from src.orchestrator.registry import connect_clients, load_server_configs

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SERVERS_PATH = REPO_ROOT / "configs" / "mcp_servers.json"
DEFAULT_PLAN_PATH = REPO_ROOT / "configs" / "pipelines" / "default.json"


async def run_mcp_async(
    noisy_path: str | Path,
    processed_dir: str | Path,
    report_dir: str | Path,
    *,
    dataset: str,
    seed: int,
    human_decision: str = "approve",
    plan_path: str | Path = DEFAULT_PLAN_PATH,
    servers_path: str | Path = DEFAULT_SERVERS_PATH,
) -> dict[str, Any]:
    """Executa o orquestrador via clientes MCP e devolve o relatório do cenário."""
    processed = Path(processed_dir)
    processed.mkdir(parents=True, exist_ok=True)
    thread_id = f"{dataset}-seed{seed}"
    store = SqliteStateStore(processed / "checkpoints.sqlite")

    plan = load_plan(plan_path)
    configs = load_server_configs(servers_path, cwd=REPO_ROOT)
    async with connect_clients(configs) as clients:
        state = await run_orchestrator(
            clients,
            str(noisy_path),
            str(processed),
            plan=plan,
            human_decision=human_decision,
            thread_id=thread_id,
            state_store=store,
        )

    report = {
        "scenario": "mcp",
        "dataset": dataset,
        "seed": seed,
        "timestamp_utc": utc_timestamp(),
        "input_noisy_path": str(noisy_path),
        "processed_path": state.get("final_dataset_path"),
        "plan_name": plan.name,
        "plan_path": str(plan_path),
        "plan": state.get("plan", []),
        "available_tools": state.get("available_tools", []),
        "operations": state.get("operations", []),
        "status": state.get("status"),
        "human_decision": human_decision,
        "human_reviews": state.get("human_reviews", []),
        "checkpoints_persisted": store.count(thread_id),
        "errors": state.get("errors", []),
        "tool_reports": state.get("reports", []),
    }

    report_path = Path(report_dir) / f"{dataset}_seed{seed}.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report


def run_mcp(
    noisy_path: str | Path,
    processed_dir: str | Path,
    report_dir: str | Path,
    *,
    dataset: str,
    seed: int,
    human_decision: str = "approve",
    plan_path: str | Path = DEFAULT_PLAN_PATH,
    servers_path: str | Path = DEFAULT_SERVERS_PATH,
) -> dict[str, Any]:
    """Wrapper síncrono (single command) sobre :func:`run_mcp_async`."""
    return asyncio.run(
        run_mcp_async(
            noisy_path,
            processed_dir,
            report_dir,
            dataset=dataset,
            seed=seed,
            human_decision=human_decision,
            plan_path=plan_path,
            servers_path=servers_path,
        )
    )
