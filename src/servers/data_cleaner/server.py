"""Servidor MCP do Data Cleaner (FastMCP).

Este módulo NÃO contém lógica de limpeza: ele apenas registra as funções puras
de :mod:`src.servers.data_cleaner.tools` como ferramentas MCP, preservando seus
contratos de entrada/saída (cada ferramenta retorna o relatório auditável em
JSON). Assim a lógica permanece testável de forma isolada em ``tools.py`` e o
servidor é uma fina camada de exposição.
"""

from mcp.server.fastmcp import FastMCP

from src.servers.data_cleaner.tools import (
    impute_missing_values,
    profile_dataset,
    remove_duplicates,
    validate_missing_values,
)

SERVER_NAME = "data_cleaner"

# Funções puras expostas como ferramentas MCP (registradas tal como estão,
# sem reimplementação — single source of truth em tools.py).
_TOOLS = (
    profile_dataset,
    remove_duplicates,
    impute_missing_values,
    validate_missing_values,
)


def create_server() -> FastMCP:
    """Cria uma instância do servidor MCP com as ferramentas registradas."""
    server = FastMCP(SERVER_NAME)
    for tool in _TOOLS:
        server.add_tool(tool)
    return server


mcp = create_server()


if __name__ == "__main__":
    mcp.run()
