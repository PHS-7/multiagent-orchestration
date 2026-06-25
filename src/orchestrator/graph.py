"""Orquestrador stateful da arquitetura proposta (LangGraph).

Este grafo executa o fluxo de pré-processamento chamando ferramentas
EXCLUSIVAMENTE pelo cliente MCP (:mod:`src.orchestrator.mcp_client`). Ele não
importa nada de ``src.servers`` — a separação entre orquestração (aqui) e
execução (nos servidores MCP) é o ponto central do experimento.

Fluxo: inspect_dataset -> clean_duplicates -> impute_missing -> validate_missing
-> human_review -> (approve) normalize_features -> encode_features -> finalize
-> END; em reject ou falha, human_review encaminha direto para finalize.

Determinístico e sem LLM: o ponto HITL é simulado pela decisão ``human_decision``
no estado. Erros das ferramentas MCP são capturados, registrados em ``errors`` e
refletidos em ``status`` (sem ocultação).
"""

from pathlib import Path
from typing import Any

from langgraph.graph import END, START, StateGraph

from src.orchestrator.checkpoints import build_checkpointer
from src.orchestrator.mcp_client import MCPClientError, MCPToolClient
from src.orchestrator.state import (
    APPROVE,
    PENDING,
    REJECT,
    STATUS_COMPLETED,
    STATUS_FAILED,
    STATUS_REJECTED,
    STATUS_RUNNING,
    PreprocessingState,
    initial_state,
)


def _failed(state: PreprocessingState) -> bool:
    return state.get("status") == STATUS_FAILED


async def _safe_tool_call(
    client: MCPToolClient, tool: str, arguments: dict[str, Any]
) -> tuple[dict[str, Any] | None, str | None]:
    """Chama uma ferramenta MCP devolvendo (relatório, mensagem_de_erro)."""
    try:
        return await client.call_tool(tool, arguments), None
    except MCPClientError as exc:
        return None, str(exc)


class PreprocessingOrchestrator:
    """Constrói e executa o grafo LangGraph sobre clientes MCP conectados."""

    def __init__(
        self,
        dc_client: MCPToolClient,
        fe_client: MCPToolClient | None = None,
        *,
        normalize_method: str = "minmax",
    ) -> None:
        self._dc = dc_client
        self._fe = fe_client
        self._normalize_method = normalize_method

    def build(self, *, checkpointer: Any = None) -> Any:
        """Monta e compila o grafo com checkpointer (stateful)."""
        graph = StateGraph(PreprocessingState)
        graph.add_node("inspect_dataset", self._inspect_dataset)
        graph.add_node("clean_duplicates", self._clean_duplicates)
        graph.add_node("impute_missing", self._impute_missing)
        graph.add_node("validate_missing", self._validate_missing)
        graph.add_node("human_review", self._human_review)
        graph.add_node("normalize_features", self._normalize_features)
        graph.add_node("encode_features", self._encode_features)
        graph.add_node("finalize", self._finalize)

        graph.add_edge(START, "inspect_dataset")
        graph.add_edge("inspect_dataset", "clean_duplicates")
        graph.add_edge("clean_duplicates", "impute_missing")
        graph.add_edge("impute_missing", "validate_missing")
        graph.add_edge("validate_missing", "human_review")
        graph.add_conditional_edges(
            "human_review",
            self._route_after_review,
            {"normalize_features": "normalize_features", "finalize": "finalize"},
        )
        graph.add_edge("normalize_features", "encode_features")
        graph.add_edge("encode_features", "finalize")
        graph.add_edge("finalize", END)
        return graph.compile(checkpointer=checkpointer or build_checkpointer())

    # ----------------------------------------------------------------- nós

    async def _inspect_dataset(self, state: PreprocessingState) -> dict[str, Any]:
        report, error = await _safe_tool_call(
            self._dc, "profile_dataset", {"input_path": state["input_path"]}
        )
        if error:
            return {"errors": [f"inspect_dataset: {error}"], "status": STATUS_FAILED}
        return {"operations": ["profile_dataset"], "reports": [report]}

    async def _clean_duplicates(self, state: PreprocessingState) -> dict[str, Any]:
        if _failed(state):
            return {}
        output = str(Path(state["output_dir"]) / "01_deduplicated.csv")
        report, error = await _safe_tool_call(
            self._dc,
            "remove_duplicates",
            {"input_path": state["current_dataset_path"], "output_path": output},
        )
        if error:
            return {"errors": [f"clean_duplicates: {error}"], "status": STATUS_FAILED}
        return {
            "current_dataset_path": output,
            "operations": ["remove_duplicates"],
            "reports": [report],
        }

    async def _impute_missing(self, state: PreprocessingState) -> dict[str, Any]:
        if _failed(state):
            return {}
        output = str(Path(state["output_dir"]) / "02_imputed.csv")
        report, error = await _safe_tool_call(
            self._dc,
            "impute_missing_values",
            {"input_path": state["current_dataset_path"], "output_path": output},
        )
        if error:
            return {"errors": [f"impute_missing: {error}"], "status": STATUS_FAILED}
        return {
            "current_dataset_path": output,
            "operations": ["impute_missing_values"],
            "reports": [report],
        }

    async def _validate_missing(self, state: PreprocessingState) -> dict[str, Any]:
        if _failed(state):
            return {}
        report, error = await _safe_tool_call(
            self._dc,
            "validate_missing_values",
            {"input_path": state["current_dataset_path"]},
        )
        if error:
            return {"errors": [f"validate_missing: {error}"], "status": STATUS_FAILED}
        return {"operations": ["validate_missing_values"], "reports": [report]}

    async def _human_review(self, state: PreprocessingState) -> dict[str, Any]:
        """Ponto HITL simulado: decide pela ``human_decision`` no estado."""
        if _failed(state):
            return {}
        if state.get("human_decision", PENDING) == REJECT:
            return {
                "operations": ["human_review"],
                "human_approval_required": False,
                "status": STATUS_REJECTED,
            }
        return {"operations": ["human_review"], "human_approval_required": False}

    def _route_after_review(self, state: PreprocessingState) -> str:
        if state.get("status") in (STATUS_FAILED, STATUS_REJECTED):
            return "finalize"
        return "normalize_features"

    async def _normalize_features(self, state: PreprocessingState) -> dict[str, Any]:
        if _failed(state):
            return {}
        if self._fe is None:
            return {"operations": ["normalize_features:skipped"]}
        output = str(Path(state["output_dir"]) / "03_normalized.csv")
        report, error = await _safe_tool_call(
            self._fe,
            "normalize_numeric_columns",
            {
                "input_path": state["current_dataset_path"],
                "output_path": output,
                "method": self._normalize_method,
            },
        )
        if error:
            return {"errors": [f"normalize_features: {error}"], "status": STATUS_FAILED}
        return {
            "current_dataset_path": output,
            "operations": ["normalize_numeric_columns"],
            "reports": [report],
        }

    async def _encode_features(self, state: PreprocessingState) -> dict[str, Any]:
        if _failed(state):
            return {}
        if self._fe is None:
            return {"operations": ["encode_features:skipped"]}
        output = str(Path(state["output_dir"]) / "04_encoded.csv")
        report, error = await _safe_tool_call(
            self._fe,
            "encode_categorical_columns",
            {"input_path": state["current_dataset_path"], "output_path": output},
        )
        if error:
            return {"errors": [f"encode_features: {error}"], "status": STATUS_FAILED}
        return {
            "current_dataset_path": output,
            "operations": ["encode_categorical_columns"],
            "reports": [report],
        }

    async def _finalize(self, state: PreprocessingState) -> dict[str, Any]:
        """Agrega o resultado e define ``final_dataset_path``."""
        status = state.get("status", STATUS_RUNNING)
        if status == STATUS_FAILED:
            return {"operations": ["finalize"]}
        if status == STATUS_REJECTED:
            return {
                "operations": ["finalize"],
                "final_dataset_path": state["current_dataset_path"],
            }
        return {
            "operations": ["finalize"],
            "final_dataset_path": state["current_dataset_path"],
            "status": STATUS_COMPLETED,
        }


async def run_orchestrator(
    dc_client: MCPToolClient,
    input_path: str,
    output_dir: str,
    *,
    fe_client: MCPToolClient | None = None,
    human_decision: str = APPROVE,
    normalize_method: str = "minmax",
    thread_id: str = "default",
    state_store: Any = None,
) -> dict[str, Any]:
    """Executa o grafo e devolve o estado final (relatório agregado).

    Cria ``output_dir`` se necessário (artefatos intermediários vão para lá; o
    dataset original nunca é sobrescrito). Se ``state_store`` for fornecido, os
    snapshots de checkpoint do grafo são persistidos em SQLite.
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    orchestrator = PreprocessingOrchestrator(
        dc_client, fe_client, normalize_method=normalize_method
    )
    app = orchestrator.build()
    config = {"configurable": {"thread_id": thread_id}}
    final_state = await app.ainvoke(
        initial_state(input_path, str(output_path), human_decision=human_decision),
        config,
    )

    if state_store is not None:
        history = [snapshot.values for snapshot in app.get_state_history(config)]
        state_store.save_snapshots(thread_id, list(reversed(history)))

    return final_state
