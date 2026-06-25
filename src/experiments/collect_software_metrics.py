"""Coleta de métricas de Engenharia de Software por componente.

Mede, por componente (baseline, orquestrador MCP, servidores MCP): nº de
arquivos, LOC/SLOC, complexidade ciclomática (Radon) e importações diretas de
``tools.py``.

IMPORTANTE: estas métricas são INDICADORES INDIRETOS de impacto de mudança e
acoplamento — não medidas absolutas de desacoplamento.
"""

import ast
import csv
import json
from pathlib import Path
from typing import Any

from radon.complexity import cc_visit
from radon.raw import analyze

COMPONENTS = {
    "baseline": "src/baseline",
    "orchestrator_mcp": "src/orchestrator",
    "mcp_servers": "src/servers",
}


def _is_tools_module(module: str | None, names: list[str]) -> bool:
    module = module or ""
    if "src.servers" not in module:
        return False
    return "tools" in module or "tools" in names


def _references_tools(node: ast.AST) -> bool:
    """True se o nó importa um módulo ``tools`` de ``src.servers``."""
    if isinstance(node, ast.ImportFrom):
        return _is_tools_module(node.module, [alias.name for alias in node.names])
    if isinstance(node, ast.Import):
        return any(_is_tools_module(alias.name, []) for alias in node.names)
    return False


def _count_tool_imports(source: str) -> int:
    return sum(1 for node in ast.walk(ast.parse(source)) if _references_tools(node))


def component_metrics(path: str | Path) -> dict[str, Any]:
    """Agrega métricas de todos os arquivos ``.py`` sob ``path``."""
    files = sorted(Path(path).rglob("*.py"))
    loc = sloc = total_cc = blocks = direct_imports = 0
    for file in files:
        source = file.read_text(encoding="utf-8")
        raw = analyze(source)
        loc += raw.loc
        sloc += raw.sloc
        complexities = cc_visit(source)
        total_cc += sum(block.complexity for block in complexities)
        blocks += len(complexities)
        direct_imports += _count_tool_imports(source)
    return {
        "files": len(files),
        "loc": loc,
        "sloc": sloc,
        "total_cc": total_cc,
        "avg_cc": total_cc / blocks if blocks else 0.0,
        "direct_tool_imports": direct_imports,
        "imports_tools_directly": direct_imports > 0,
    }


def collect_software_metrics(root: str | Path = ".") -> dict[str, Any]:
    """Métricas por componente, relativas à raiz do repositório."""
    return {
        component: component_metrics(Path(root) / relative)
        for component, relative in COMPONENTS.items()
    }


def save_software_metrics(
    metrics: dict[str, Any], csv_path: str | Path, json_path: str | Path
) -> None:
    """Persiste as métricas de software em JSON e CSV."""
    Path(json_path).parent.mkdir(parents=True, exist_ok=True)
    Path(json_path).write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    records = [{"component": component, **values} for component, values in metrics.items()]
    fieldnames = ["component", *sorted(next(iter(metrics.values())).keys())]
    with Path(csv_path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)
