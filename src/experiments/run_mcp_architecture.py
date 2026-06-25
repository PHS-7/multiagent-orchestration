"""Executa o cenário MCP + LangGraph (arquitetura proposta).

Usa o orquestrador LangGraph e o cliente MCP já implementados — as ferramentas
são chamadas via protocolo MCP (stdio), sem importar ``tools.py``. Registra um
relatório auditável com cenário, dataset, semente, timestamp, operações,
checkpoints persistidos e a decisão HITL simulada.
"""

import asyncio
import json
import os
from pathlib import Path
from typing import Any

from src.common.audit import utc_timestamp
from src.orchestrator.checkpoints import SqliteStateStore
from src.orchestrator.graph import run_orchestrator
from src.orchestrator.mcp_client import MCPToolClient, python_module_server

REPO_ROOT = Path(__file__).resolve().parents[2]


def _server_config(name: str, module: str):
    return python_module_server(name, module, cwd=str(REPO_ROOT), env=dict(os.environ))


async def run_mcp_async(
    noisy_path: str | Path,
    processed_dir: str | Path,
    report_dir: str | Path,
    *,
    dataset: str,
    seed: int,
    human_decision: str = "approve",
) -> dict[str, Any]:
    """Executa o orquestrador via clientes MCP e devolve o relatório do cenário."""
    processed = Path(processed_dir)
    processed.mkdir(parents=True, exist_ok=True)
    thread_id = f"{dataset}-seed{seed}"
    store = SqliteStateStore(processed / "checkpoints.sqlite")

    dc_config = _server_config("data-cleaner", "src.servers.data_cleaner.server")
    fe_config = _server_config("feature-engineer", "src.servers.feature_engineer.server")
    async with (
        MCPToolClient(dc_config) as data_cleaner,
        MCPToolClient(fe_config) as feature_engineer,
    ):
        state = await run_orchestrator(
            data_cleaner,
            str(noisy_path),
            str(processed),
            fe_client=feature_engineer,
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
        "operations": state.get("operations", []),
        "status": state.get("status"),
        "human_decision": human_decision,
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
        )
    )
