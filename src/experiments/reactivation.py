"""Experimento de reativação: o supervisor diante de um objetivo não atingido.

Nos experimentos principais o agente de limpeza atinge o objetivo na primeira
ativação, de modo que o caminho de reativação do supervisor não é exercitado.
Aqui a falha é INDUZIDA pela configuração do agente (não pelos dados), em três
equipes executadas sobre o mesmo dataset ruidoso:

- ``padrao``: equipe dos experimentos principais (referência);
- ``reativacao``: o agente de limpeza só trata colunas categóricas quando é
  reativado; o objetivo falha na primeira ativação e é atingido na segunda;
- ``esgotamento``: o agente de limpeza não tem regras para colunas
  categóricas; o objetivo não é atingido e o supervisor encerra com falha após
  ``max_attempts`` ativações, sem ativar o agente seguinte.

Para cada execução registra as ativações de cada agente, as verificações de
objetivo, as decisões por ativação, o estado final e se a saída é idêntica
(SHA-256) à da equipe padrão.

Uso:
    poetry run python -m src.experiments.reactivation --seeds 1-10
"""

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

from src.common.audit import utc_timestamp
from src.experiments.generate_noise import generate_noise
from src.experiments.multiagent import DATASETS, _parse_seeds, run_team_scenario

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_DIR = REPO_ROOT / "artifacts" / "reactivation"
TEAMS = {
    "padrao": REPO_ROOT / "configs" / "teams" / "default.json",
    "reativacao": REPO_ROOT / "configs" / "experiments" / "equipe_reativacao.json",
    "esgotamento": REPO_ROOT / "configs" / "experiments" / "equipe_esgotamento.json",
}
FIELDS = (
    "dataset", "seed", "team", "status", "agents_activated", "first_agent_activations",
    "goal_checks", "goal_checks_failed", "decisions_attempt1", "decisions_attempt2",
    "tool_calls", "next_agent_activated", "output_equals_default", "errors",
)


def _sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def summarize_state(state: dict[str, Any]) -> dict[str, Any]:
    """Medidas de coordenação extraídas do estado final da equipe."""
    handoffs = state.get("handoffs", [])
    agents = list(dict.fromkeys(h["to"] for h in handoffs))
    first = agents[0] if agents else None
    goal_reports = [
        report for report in state.get("reports", [])
        if str(report.get("operation", "")).startswith("validate")
    ]
    decisions = state.get("decisions", [])
    return {
        "status": state.get("status"),
        "agents_activated": len(agents),
        "first_agent_activations": sum(1 for h in handoffs if h["to"] == first),
        "goal_checks": len(goal_reports),
        "goal_checks_failed": sum(1 for r in goal_reports if r.get("status") != "success"),
        "decisions_attempt1": sum(
            1 for d in decisions if d["agent"] == first and d["attempt"] == 1
        ),
        "decisions_attempt2": sum(
            1 for d in decisions if d["agent"] == first and d["attempt"] == 2
        ),
        "tool_calls": sum(1 for op in state.get("operations", []) if ":" in op),
        "next_agent_activated": len(agents) > 1,
        "errors": " | ".join(state.get("errors", [])),
    }


def run_one(raw_path: str | Path, *, dataset: str, seed: int, target: str,
            work_root: Path) -> list[dict[str, Any]]:
    workdir = work_root / f"{dataset}_seed{seed}"
    if workdir.exists():
        shutil.rmtree(workdir)
    workdir.mkdir(parents=True)
    noisy = workdir / "noisy.csv"
    generate_noise(raw_path, noisy, seed=seed, dataset=dataset, protected_columns=[target])

    rows: list[dict[str, Any]] = []
    reference: str | None = None
    for label, team_path in TEAMS.items():
        state = run_team_scenario(
            noisy, workdir / label, protected_columns=[target], team_path=team_path,
            thread_id=f"{dataset}-seed{seed}-{label}",
        )
        final = state.get("final_dataset_path")
        digest = _sha256(final) if final else None
        if label == "padrao":
            reference = digest
        row = {"dataset": dataset, "seed": seed, "team": label, **summarize_state(state),
               "output_equals_default": bool(digest) and digest == reference}
        rows.append(row)
        (workdir / f"{label}_state.json").write_text(
            json.dumps({k: state.get(k) for k in ("status", "operations", "decisions",
                                                  "handoffs", "errors", "final_dataset_path")},
                       indent=2, ensure_ascii=False), encoding="utf-8")
    return rows


def run_experiment(seeds: list[int], *, datasets: list[str],
                   output_dir: str | Path = DEFAULT_OUTPUT_DIR) -> list[dict[str, Any]]:
    out = Path(output_dir)
    rows: list[dict[str, Any]] = []
    for dataset in datasets:
        raw = REPO_ROOT / "datasets" / "raw" / f"{dataset}.csv"
        for seed in seeds:
            rows.extend(run_one(raw, dataset=dataset, seed=seed,
                                target=DATASETS[dataset]["target"], work_root=out / "work"))
    out.mkdir(parents=True, exist_ok=True)
    with (out / "reactivation.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(FIELDS))
        writer.writeheader()
        writer.writerows(rows)
    (out / "reactivation.json").write_text(
        json.dumps({"experiment": "reactivation", "timestamp_utc": utc_timestamp(),
                    "seeds": seeds, "datasets": datasets,
                    "teams": {k: str(v.relative_to(REPO_ROOT)) for k, v in TEAMS.items()},
                    "rows": rows}, indent=2, ensure_ascii=False), encoding="utf-8")
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Experimento de reativação de agentes")
    parser.add_argument("--seeds", default="1-10")
    parser.add_argument("--datasets", default="titanic,california")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    args = parser.parse_args(argv)
    rows = run_experiment(_parse_seeds(args.seeds), datasets=args.datasets.split(","),
                          output_dir=args.output_dir)
    for row in rows:
        print(f"{row['dataset']:<11}seed={row['seed']:<3}{row['team']:<12}{row['status']:<10}"
              f"ativações={row['first_agent_activations']} "
              f"falhas_objetivo={row['goal_checks_failed']} "
              f"próximo_agente={row['next_agent_activated']} "
              f"igual_padrão={row['output_equals_default']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
