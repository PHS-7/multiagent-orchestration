"""Servidor MCP do Feature Engineer (FastMCP).

Este módulo NÃO contém lógica de engenharia de variáveis: ele apenas registra
as funções puras de :mod:`src.servers.feature_engineer.tools` como ferramentas
MCP, preservando seus contratos de entrada/saída (cada ferramenta retorna o
relatório auditável em JSON). A lógica permanece testável de forma isolada em
``tools.py`` e o servidor é uma fina camada de exposição.
"""

from mcp.server.fastmcp import FastMCP

from src.servers.feature_engineer.tools import (
    encode_categorical_columns,
    normalize_numeric_columns,
    profile_features,
    validate_schema,
)

SERVER_NAME = "feature_engineer"

# Funções puras expostas como ferramentas MCP (registradas tal como estão,
# sem reimplementação — single source of truth em tools.py).
_TOOLS = (
    profile_features,
    normalize_numeric_columns,
    encode_categorical_columns,
    validate_schema,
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
