"""Experimento de impacto de mudança (tarefas controladas de modificação).

Cada tarefa em ``change_tasks/<tarefa>/`` traz um ``task.json`` e um
change-set por cenário (``baseline.patch`` e ``mcp.patch``), escritos como um
desenvolvedor faria a mudança em cada arquitetura. Para cada par
tarefa x cenário o experimento:

1. mede o patch sem aplicá-lo (``git apply --numstat``): linhas adicionadas e
   removidas e arquivos alterados por componente (orquestrador, ferramentas,
   configuração);
2. aplica o patch numa cópia temporária de ``src/`` e ``configs/`` e mede, no
   código do orquestrador, a complexidade ciclomática (Radon) e as referências
   diretas a ferramentas concretas, antes e depois;
3. executa o cenário modificado sobre um dataset sintético fixo e verifica que
   a mudança surtiu efeito (saída diferente da original), que os dois cenários
   modificados produzem saídas idênticas (mudanças equivalentes) e que a
   operação esperada aparece no relatório.

O "orquestrador" do baseline é ``src/baseline/`` (pipeline e registro de
ferramentas); o da arquitetura proposta é ``src/orchestrator/``. Alterar o
orquestrador exige reimplantá-lo; ``configs/`` é lido a cada execução.

As métricas são indicadores indiretos do impacto de mudança, não medidas
absolutas de desacoplamento. Os change-sets são determinísticos, portanto há
uma observação por tarefa x cenário.

Uso:
    poetry run python -m src.experiments.change_impact
"""

import argparse
import ast
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.common.audit import utc_timestamp
from src.experiments.collect_software_metrics import component_metrics

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TASKS_DIR = REPO_ROOT / "change_tasks"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "artifacts" / "change_impact"

# ``mcp``: orquestrador executando o plano declarativo; ``agents``: supervisor
# coordenando a equipe de agentes. Ambos vivem em ``src/orchestrator``.
SCENARIOS = ("baseline", "mcp", "agents")
# Cenários de etapas fixas, cujas saídas modificadas devem ser idênticas entre si.
FIXED_SCENARIOS = ("baseline", "mcp")
ORCHESTRATOR_DIRS = {
    "baseline": "src/baseline",
    "mcp": "src/orchestrator",
    "agents": "src/orchestrator",
}
COMPONENTS = ("orchestrator", "tools", "config", "other")
_SNAPSHOT_DIRS = ("src", "configs")
_SUCCESS = {"success", "completed"}

# Executado num subprocesso com cwd na cópia: importa o código MODIFICADO.
_RUNNER = """
import json, sys
scenario, data, out = sys.argv[1:4]
if scenario == "baseline":
    from src.baseline.stateless_pipeline import run_stateless_baseline
    r = run_stateless_baseline(data, out)
    result = {"final_path": r["output_path"], "status": r["status"],
              "operations": r["details"]["operations"]}
elif scenario == "agents":
    from src.experiments.multiagent import run_team_scenario, tool_operations
    r = run_team_scenario(data, out, protected_columns=["target"])
    result = {"final_path": r["final_dataset_path"], "status": r["status"],
              "operations": tool_operations(r), "errors": r["errors"]}
else:
    from src.experiments.run_mcp_architecture import run_mcp
    r = run_mcp(data, out, out + "/reports", dataset="change_probe", seed=0)
    result = {"final_path": r["processed_path"], "status": r["status"],
              "operations": r["operations"], "errors": r["errors"]}
print(json.dumps(result))
"""

CSV_FIELDS = (
    "task",
    "scenario",
    "files_changed",
    "files_changed_orchestrator",
    "files_changed_tools",
    "files_changed_config",
    "loc_added_orchestrator",
    "loc_removed_orchestrator",
    "delta_loc_orchestrator",
    "delta_loc_tools",
    "delta_loc_config",
    "delta_loc_total",
    "cc_orchestrator_before",
    "cc_orchestrator_after",
    "delta_cc_orchestrator",
    "tool_refs_orchestrator_before",
    "tool_refs_orchestrator_after",
    "requires_orchestrator_redeploy",
    "run_status",
    "effect_observed",
    "expected_operation_found",
    "equivalent_across_scenarios",
    "output_sha256",
)


# ------------------------------------------------------------ medição estática


def component_of(path: str, scenario: str) -> str:
    """Classifica um arquivo alterado no componente do cenário."""
    if path.startswith(ORCHESTRATOR_DIRS[scenario] + "/"):
        return "orchestrator"
    if path.startswith("src/servers/"):
        return "tools"
    if path.startswith("configs/"):
        return "config"
    return "other"


def patch_numstat(patch: str | Path) -> list[tuple[int, int, str]]:
    """(adicionadas, removidas, caminho) por arquivo, sem aplicar o patch."""
    result = subprocess.run(
        ["git", "apply", "--numstat", str(patch)],
        check=True,
        capture_output=True,
        text=True,
    )
    rows = []
    for line in result.stdout.splitlines():
        added, removed, path = line.split("\t", 2)
        rows.append((_count(added), _count(removed), path))
    return rows


def _count(value: str) -> int:
    return 0 if value == "-" else int(value)  # "-" = arquivo binário


def change_summary(numstat: Iterable[tuple[int, int, str]], scenario: str) -> dict[str, Any]:
    """Agrega o numstat por componente (ΔLOC = adicionadas + removidas)."""
    added = dict.fromkeys(COMPONENTS, 0)
    removed = dict.fromkeys(COMPONENTS, 0)
    files = dict.fromkeys(COMPONENTS, 0)
    for plus, minus, path in numstat:
        component = component_of(path, scenario)
        added[component] += plus
        removed[component] += minus
        files[component] += 1
    delta = {c: added[c] + removed[c] for c in COMPONENTS}
    return {
        "files_changed": sum(files.values()),
        "files_changed_orchestrator": files["orchestrator"],
        "files_changed_tools": files["tools"],
        "files_changed_config": files["config"],
        "loc_added_orchestrator": added["orchestrator"],
        "loc_removed_orchestrator": removed["orchestrator"],
        "delta_loc_orchestrator": delta["orchestrator"],
        "delta_loc_tools": delta["tools"],
        "delta_loc_config": delta["config"],
        "delta_loc_total": sum(delta.values()),
    }


def concrete_tool_names(root: str | Path) -> set[str]:
    """Funções públicas definidas nos ``tools.py`` dos servidores."""
    names: set[str] = set()
    for tools_file in Path(root).glob("src/servers/*/tools.py"):
        tree = ast.parse(tools_file.read_text(encoding="utf-8"))
        names.update(
            node.name
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and not node.name.startswith("_")
        )
    return names


def tool_references(directory: str | Path, tool_names: set[str]) -> int:
    """Conta referências a ferramentas concretas no código de ``directory``.

    Considera literais de texto iguais ao nome, atributos/nomes Python e
    importações nominais (``from ... import <ferramenta>``).
    """
    total = 0
    for source in sorted(Path(directory).rglob("*.py")):
        for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
            total += _is_tool_reference(node, tool_names)
    return total


def _is_tool_reference(node: ast.AST, names: set[str]) -> int:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return int(node.value in names)
    if isinstance(node, ast.Attribute):
        return int(node.attr in names)
    if isinstance(node, ast.Name):
        return int(node.id in names)
    if isinstance(node, ast.ImportFrom):
        return sum(alias.name in names for alias in node.names)
    return 0


def orchestrator_metrics(root: Path, scenario: str, tool_names: set[str]) -> dict[str, int]:
    directory = root / ORCHESTRATOR_DIRS[scenario]
    return {
        "cc": component_metrics(directory)["total_cc"],
        "tool_refs": tool_references(directory, tool_names),
    }


# --------------------------------------------------------- cópia e execução


def snapshot(source_root: Path, destination: Path) -> Path:
    """Copia ``src/`` e ``configs/`` (sem caches) para ``destination``."""
    for name in _SNAPSHOT_DIRS:
        shutil.copytree(
            source_root / name,
            destination / name,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
    return destination


def apply_patch(patch: Path, root: Path) -> None:
    """Aplica o patch na cópia (falha com a mensagem do git se não aplicar)."""
    # Impede o git de subir até um repositório que contenha a cópia.
    env = {**os.environ, "GIT_CEILING_DIRECTORIES": str(root.parent)}
    result = subprocess.run(
        ["git", "apply", "--whitespace=nowarn", str(patch.resolve())],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"patch não aplicável ({patch}): {result.stderr.strip()}")


def run_scenario(root: Path, scenario: str, dataset: Path, workdir: Path) -> dict[str, Any]:
    """Executa o cenário (código da cópia ``root``) e devolve o resultado."""
    out = workdir / f"out_{scenario}"
    result = subprocess.run(
        [sys.executable, "-c", _RUNNER, scenario, str(dataset), str(out)],
        cwd=root,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        return {"status": "error", "operations": [], "sha256": None,
                "errors": [result.stderr.strip()[-2000:]]}
    payload = json.loads(result.stdout.strip().splitlines()[-1])
    final = payload.get("final_path")
    payload["sha256"] = file_sha256(final) if final and Path(final).is_file() else None
    return payload


def file_sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_probe_dataset(path: Path, *, seed: int = 0, n: int = 200) -> Path:
    """Dataset sintético fixo com ausentes, duplicatas, outliers e categórica."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "x1": rng.normal(50.0, 10.0, n),
            "x2": rng.uniform(0.0, 1.0, n),
            "cat": rng.choice(["a", "b", "c"], n),
            "target": rng.integers(0, 2, n),
        }
    )
    df.loc[rng.choice(n, 6, replace=False), "x1"] = 500.0
    for column in ("x1", "x2"):
        df.loc[rng.choice(n, 15, replace=False), column] = np.nan
    duplicates = df.sample(10, random_state=seed)
    pd.concat([df, duplicates], ignore_index=True).to_csv(path, index=False)
    return path


# ------------------------------------------------------------- experimento


def load_tasks(tasks_dir: Path) -> list[dict[str, Any]]:
    tasks = []
    for task_dir in sorted(p for p in tasks_dir.iterdir() if (p / "task.json").is_file()):
        meta = json.loads((task_dir / "task.json").read_text(encoding="utf-8"))
        tasks.append({**meta, "dir": task_dir, "name": task_dir.name})
    if not tasks:
        raise FileNotFoundError(f"nenhuma tarefa (task.json) em {tasks_dir}")
    return tasks


def _measure(
    task: dict[str, Any],
    scenario: str,
    reference: dict[str, Any],
    probe: Path,
    workdir: Path,
    repo_root: Path,
) -> dict[str, Any]:
    patch = task["dir"] / f"{scenario}.patch"
    row: dict[str, Any] = {"task": task["name"], "scenario": scenario}
    row.update(change_summary(patch_numstat(patch), scenario))

    copy = snapshot(repo_root, workdir / f"{task['name']}_{scenario}" / "repo")
    apply_patch(patch, copy)
    names = concrete_tool_names(copy)
    before = orchestrator_metrics(reference["root"], scenario, names)
    after = orchestrator_metrics(copy, scenario, names)
    run = run_scenario(copy, scenario, probe, copy.parent)

    expected = task.get("expected_operation")
    row.update(
        {
            "cc_orchestrator_before": before["cc"],
            "cc_orchestrator_after": after["cc"],
            "delta_cc_orchestrator": after["cc"] - before["cc"],
            "tool_refs_orchestrator_before": before["tool_refs"],
            "tool_refs_orchestrator_after": after["tool_refs"],
            "requires_orchestrator_redeploy": row["files_changed_orchestrator"] > 0,
            "run_status": run["status"],
            "effect_observed": run["sha256"] is not None
            and run["sha256"] != reference["runs"][scenario]["sha256"],
            "expected_operation_found": expected is None or expected in run["operations"],
            "output_sha256": run["sha256"],
            "operations": run["operations"],
            "errors": run.get("errors", []),
        }
    )
    return row


def run_change_impact(
    tasks_dir: str | Path = DEFAULT_TASKS_DIR,
    output_dir: str | Path | None = DEFAULT_OUTPUT_DIR,
    *,
    repo_root: str | Path = REPO_ROOT,
) -> dict[str, Any]:
    """Executa todas as tarefas nos dois cenários e devolve o relatório."""
    repo_root = Path(repo_root)
    tasks = load_tasks(Path(tasks_dir))
    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="change_impact_") as tmp:
        workdir = Path(tmp)
        probe = build_probe_dataset(workdir / "probe.csv")
        base = snapshot(repo_root, workdir / "original" / "repo")
        reference = {
            "root": base,
            "runs": {s: run_scenario(base, s, probe, base.parent) for s in SCENARIOS},
        }
        for task in tasks:
            measured = [
                _measure(task, s, reference, probe, workdir, repo_root)
                for s in SCENARIOS
                if (task["dir"] / f"{s}.patch").is_file()
            ]
            fixed = [row for row in measured if row["scenario"] in FIXED_SCENARIOS]
            hashes = {row["output_sha256"] for row in fixed}
            equivalent = len(fixed) == len(FIXED_SCENARIOS) and len(hashes) == 1 and (
                None not in hashes
            )
            for row in measured:
                # A equipe decide por coluna: sua saída não é comparável byte a
                # byte com a dos cenários de etapas fixas.
                row["equivalent_across_scenarios"] = (
                    equivalent if row["scenario"] in FIXED_SCENARIOS else None
                )
                row["title"] = task.get("title", task["name"])
            rows.extend(measured)

    original = reference["runs"]
    report = {
        "scenario": "change_impact",
        "timestamp_utc": utc_timestamp(),
        "base_commit": _git_head(repo_root),
        "working_tree_clean": _git_clean(repo_root),
        "original_outputs_equivalent": original["baseline"]["sha256"]
        == original["mcp"]["sha256"],
        "original_sha256": {s: original[s]["sha256"] for s in SCENARIOS},
        "rows": rows,
    }
    if output_dir is not None:
        save_change_impact(report, Path(output_dir))
    return report


def _git_head(root: Path) -> str | None:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True
    )
    return result.stdout.strip() or None


def _git_clean(root: Path) -> bool | None:
    """``True`` se não há alterações locais (o commit-base descreve o código)."""
    result = subprocess.run(
        ["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True
    )
    return None if result.returncode != 0 else not result.stdout.strip()


def save_change_impact(report: dict[str, Any], output_dir: Path) -> None:
    """Persiste o relatório completo (JSON) e a tabela resumo (CSV)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "change_impact.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    with (output_dir / "change_impact.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(CSV_FIELDS), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(report["rows"])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Experimento de impacto de mudança")
    parser.add_argument("--tasks-dir", default=str(DEFAULT_TASKS_DIR))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    args = parser.parse_args(argv)
    report = run_change_impact(args.tasks_dir, args.output_dir)
    header = f"{'tarefa':<26}{'cenário':<10}{'ΔLOC orq':>9}{'ΔLOC total':>11}"
    header += f"{'ΔCC orq':>8}{'redeploy':>9}{'equiv.':>7}"
    print(header)
    for row in report["rows"]:
        print(
            f"{row['task']:<26}{row['scenario']:<10}{row['delta_loc_orchestrator']:>9}"
            f"{row['delta_loc_total']:>11}{row['delta_cc_orchestrator']:>8}"
            f"{str(row['requires_orchestrator_redeploy']):>9}"
            f"{str(row['equivalent_across_scenarios']):>7}"
        )


if __name__ == "__main__":
    main()
