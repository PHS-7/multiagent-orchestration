"""Cliente MCP genérico da arquitetura proposta (transporte stdio).

Esta camada conversa com os servidores MCP (Data Cleaner, Feature Engineer e
quaisquer outros) **exclusivamente pelo protocolo MCP** — iniciando o servidor
como subprocesso stdio, negociando a sessão e invocando ferramentas pelo nome.

DIFERENÇA ARQUITETURAL (vs. baseline): o baseline importa diretamente as
funções de ``tools.py``; este cliente NÃO importa nada de ``src.servers`` —
toda interação acontece via protocolo. É deliberadamente genérico para
conectar-se a mais de um servidor.

LangGraph ainda não é implementado aqui; esta camada será consumida por ele
numa fatia posterior.
"""

import json
import sys
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


class MCPClientError(RuntimeError):
    """Erro base do cliente MCP."""


class MCPConnectionError(MCPClientError):
    """Falha ao iniciar ou conectar ao servidor MCP."""


class MCPToolError(MCPClientError):
    """Erro retornado pelo servidor ao chamar uma ferramenta."""


@dataclass(frozen=True)
class MCPServerConfig:
    """Configuração de um servidor MCP a ser iniciado via stdio."""

    name: str
    command: str
    args: list[str] = field(default_factory=list)
    cwd: str | None = None
    env: dict[str, str] | None = None


def python_module_server(
    name: str,
    module: str,
    *,
    cwd: str | None = None,
    env: dict[str, str] | None = None,
    python: str | None = None,
) -> MCPServerConfig:
    """Cria uma config genérica que sobe um servidor via ``python -m <module>``.

    Não referencia nenhum servidor específico — ``module`` é o caminho de
    importação do servidor MCP desejado.
    """
    return MCPServerConfig(
        name=name,
        command=python or sys.executable,
        args=["-m", module],
        cwd=cwd,
        env=env,
    )


class MCPToolClient:
    """Cliente para um único servidor MCP (conecta, lista, chama, encerra)."""

    def __init__(self, config: MCPServerConfig) -> None:
        self._config = config
        self._stack: AsyncExitStack | None = None
        self._session: ClientSession | None = None

    @property
    def name(self) -> str:
        return self._config.name

    async def connect(self) -> None:
        """Inicia o servidor (subprocesso stdio) e negocia a sessão MCP."""
        if self._session is not None:
            return
        params = StdioServerParameters(
            command=self._config.command,
            args=list(self._config.args),
            cwd=self._config.cwd,
            env=self._config.env,
        )
        stack = AsyncExitStack()
        try:
            read, write = await stack.enter_async_context(stdio_client(params))
            session = await stack.enter_async_context(ClientSession(read, write))
            await session.initialize()
        except Exception as exc:  # noqa: BLE001 - reembrulhado em erro controlado
            await stack.aclose()
            raise MCPConnectionError(
                f"Falha ao conectar ao servidor MCP '{self._config.name}': {exc}"
            ) from exc
        self._stack = stack
        self._session = session

    async def list_tools(self) -> list[dict[str, Any]]:
        """Lista as ferramentas disponíveis (nome, descrição e schema)."""
        session = self._require_session()
        result = await session.list_tools()
        return [
            {
                "name": tool.name,
                "description": tool.description,
                "input_schema": tool.inputSchema,
            }
            for tool in result.tools
        ]

    async def call_tool(
        self, name: str, arguments: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        """Chama uma ferramenta pelo nome e devolve o resultado serializável.

        Raises:
            MCPToolError: Se o servidor sinalizar erro (ferramenta inexistente,
                parâmetros inválidos ou falha na execução).
        """
        session = self._require_session()
        result = await session.call_tool(name, arguments or {})
        if result.isError:
            raise MCPToolError(
                f"Erro ao chamar a ferramenta '{name}' em "
                f"'{self._config.name}': {_error_text(result)}"
            )
        return _result_payload(result)

    async def close(self) -> None:
        """Encerra a sessão e o subprocesso do servidor de forma segura."""
        if self._stack is not None:
            await self._stack.aclose()
        self._stack = None
        self._session = None

    async def __aenter__(self) -> "MCPToolClient":
        await self.connect()
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.close()

    def _require_session(self) -> ClientSession:
        if self._session is None:
            raise MCPClientError(
                f"Cliente MCP '{self._config.name}' não conectado; "
                "chame connect() primeiro."
            )
        return self._session


def _error_text(result: Any) -> str:
    """Extrai a mensagem de erro do primeiro bloco de texto do resultado."""
    for block in result.content:
        text = getattr(block, "text", None)
        if text:
            return text
    return "erro desconhecido"


def _result_payload(result: Any) -> dict[str, Any]:
    """Devolve o conteúdo estruturado (ou o texto JSON) como dict serializável."""
    if result.structuredContent is not None:
        return result.structuredContent
    for block in result.content:
        text = getattr(block, "text", None)
        if text:
            try:
                return json.loads(text)
            except json.JSONDecodeError:
                return {"text": text}
    return {}
