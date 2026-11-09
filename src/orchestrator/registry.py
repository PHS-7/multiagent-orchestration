"""Registro de servidores e descoberta dinâmica de ferramentas MCP.

O orquestrador não conhece servidores nem ferramentas específicas:

1. os servidores são lidos de um arquivo de configuração no formato
   ``mcpServers`` (o mesmo esquema do ``.mcp.json`` usado por hosts MCP);
2. as ferramentas são descobertas em tempo de execução via ``tools/list``
   (:meth:`MCPToolClient.list_tools`) em cada servidor conectado;
3. cada ferramenta fica associada ao cliente que a expõe e ao seu
   ``inputSchema``, usado para validar o plano e injetar caminhos de dados.

Contrato de ferramentas de dataset: uma ferramenta que declara o parâmetro
``input_path`` recebe o dataset corrente do pipeline; se declarar
``output_path``, ela produz um novo dataset, que passa a ser o corrente. Esse
contrato (e não o nome da ferramenta) é tudo o que o orquestrador assume.
"""

import json
import os
import sys
from collections.abc import AsyncIterator, Sequence
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.orchestrator.mcp_client import MCPServerConfig, MCPToolClient

INPUT_PARAM = "input_path"
OUTPUT_PARAM = "output_path"
INJECTED_PARAMS = frozenset({INPUT_PARAM, OUTPUT_PARAM})

# Comando simbólico que representa o interpretador Python corrente.
_PYTHON_ALIASES = frozenset({"python", "python3"})


class RegistryError(ValueError):
    """Configuração de servidores inválida ou ferramenta não resolvível."""


# ------------------------------------------------------------ configuração


def load_server_configs(
    path: str | Path,
    *,
    cwd: str | Path | None = None,
    inherit_env: bool = True,
) -> list[MCPServerConfig]:
    """Lê servidores MCP (transporte stdio) de um arquivo ``mcpServers``.

    ``"python"``/``"python3"`` como ``command`` é resolvido para o interpretador
    corrente (``sys.executable``), de modo que os servidores rodem no mesmo
    ambiente virtual do orquestrador. ``cwd`` padrão: diretório do arquivo de
    configuração. Com ``inherit_env``, o ambiente do processo é herdado e
    sobrescrito pelas chaves de ``env`` de cada servidor.
    """
    config_path = Path(path)
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    servers = raw.get("mcpServers") if isinstance(raw, dict) else None
    if not isinstance(servers, dict) or not servers:
        raise RegistryError(f"{config_path}: chave 'mcpServers' ausente ou vazia")

    workdir = str(cwd) if cwd is not None else str(config_path.resolve().parent)
    return [
        _server_config(name, spec, cwd=workdir, inherit_env=inherit_env)
        for name, spec in servers.items()
    ]


def _server_config(
    name: str, spec: dict[str, Any], *, cwd: str, inherit_env: bool
) -> MCPServerConfig:
    transport = spec.get("type", "stdio")
    if transport != "stdio":
        raise RegistryError(f"servidor '{name}': transporte '{transport}' não suportado")
    command = spec.get("command")
    if not command:
        raise RegistryError(f"servidor '{name}': 'command' ausente")
    if command in _PYTHON_ALIASES:
        command = sys.executable
    env = {**os.environ} if inherit_env else {}
    env.update({key: str(value) for key, value in spec.get("env", {}).items()})
    return MCPServerConfig(
        name=name,
        command=command,
        args=[str(arg) for arg in spec.get("args", [])],
        cwd=spec.get("cwd", cwd),
        env=env or None,
    )


@asynccontextmanager
async def connect_clients(
    configs: Sequence[MCPServerConfig],
) -> AsyncIterator[list[MCPToolClient]]:
    """Conecta um cliente MCP por servidor e encerra todos ao sair do bloco."""
    async with AsyncExitStack() as stack:
        clients = []
        for config in configs:
            clients.append(await stack.enter_async_context(MCPToolClient(config)))
        yield clients


# ---------------------------------------------------------------- descoberta


@dataclass(frozen=True)
class ToolBinding:
    """Ferramenta descoberta: servidor de origem, cliente e esquema de entrada."""

    server: str
    name: str
    description: str | None
    input_schema: dict[str, Any]
    client: Any = None  # MCPToolClient (None em registros construídos para teste)

    @property
    def parameters(self) -> set[str]:
        return set(self.input_schema.get("properties", {}))

    @property
    def required(self) -> set[str]:
        return set(self.input_schema.get("required", []))

    @property
    def consumes_dataset(self) -> bool:
        return INPUT_PARAM in self.parameters

    @property
    def produces_dataset(self) -> bool:
        return OUTPUT_PARAM in self.parameters

    @property
    def qualified_name(self) -> str:
        return f"{self.server}/{self.name}"


class ToolRegistry:
    """Catálogo das ferramentas expostas pelos servidores conectados."""

    def __init__(self, bindings: Sequence[ToolBinding]) -> None:
        self._by_name: dict[str, list[ToolBinding]] = {}
        for binding in bindings:
            self._by_name.setdefault(binding.name, []).append(binding)

    @classmethod
    async def discover(cls, clients: Sequence[MCPToolClient]) -> "ToolRegistry":
        """Consulta ``tools/list`` em cada servidor e monta o catálogo."""
        bindings: list[ToolBinding] = []
        for client in clients:
            for tool in await client.list_tools():
                bindings.append(
                    ToolBinding(
                        server=client.name,
                        name=tool["name"],
                        description=tool.get("description"),
                        input_schema=tool.get("input_schema") or {},
                        client=client,
                    )
                )
        return cls(bindings)

    def resolve(self, tool: str, server: str | None = None) -> ToolBinding:
        """Encontra a ferramenta pelo nome (e servidor, se houver ambiguidade)."""
        candidates = self._by_name.get(tool, [])
        if server is not None:
            candidates = [c for c in candidates if c.server == server]
        if not candidates:
            where = f" no servidor '{server}'" if server else ""
            raise RegistryError(f"ferramenta '{tool}' não encontrada{where}")
        if len(candidates) > 1:
            servers = ", ".join(sorted(c.server for c in candidates))
            raise RegistryError(
                f"ferramenta '{tool}' é ambígua (servidores: {servers}); "
                "informe 'server' no passo do plano"
            )
        return candidates[0]

    def describe(self) -> list[dict[str, Any]]:
        """Catálogo serializável (servidor, nome e descrição) para auditoria."""
        return [
            {"server": b.server, "tool": b.name, "description": b.description}
            for bindings in self._by_name.values()
            for b in bindings
        ]

    def qualified_names(self) -> list[str]:
        return sorted(b.qualified_name for bs in self._by_name.values() for b in bs)
