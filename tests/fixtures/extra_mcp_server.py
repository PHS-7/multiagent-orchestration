"""Servidor MCP "de terceiros" usado apenas nos testes de extensibilidade.

Não importa nada do projeto: basta seguir o contrato de ferramentas de dataset
(``input_path`` -> ``output_path``) para ser orquestrado pelo grafo sem
qualquer alteração no código do orquestrador.
"""

import pandas as pd
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("extra")


@mcp.tool()
def drop_columns(input_path: str, output_path: str, columns: list[str]) -> dict:
    """Remove colunas do dataset e grava o resultado num novo arquivo."""
    df = pd.read_csv(input_path)
    df.drop(columns=columns).to_csv(output_path, index=False)
    return {
        "operation": "drop_columns",
        "status": "success",
        "input_path": input_path,
        "output_path": output_path,
        "details": {"dropped_columns": columns},
    }


if __name__ == "__main__":
    mcp.run()
