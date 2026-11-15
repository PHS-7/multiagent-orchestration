"""Diagnóstico pós-hoc: efeito das colunas de identificadores no Titanic.

O baseline codifica (one-hot) todas as colunas categóricas, inclusive nome,
bilhete e cabine; a equipe de agentes não codifica colunas de alta
cardinalidade. Este script reavalia a saída do baseline sem as colunas
derivadas desses identificadores, para separar quanto da diferença de
desempenho entre os cenários vem delas.

Requer as saídas de ``src.experiments.multiagent`` em
``artifacts/multiagent/work``.

Uso:
    poetry run python -m src.experiments.diagnose_identifiers
"""

import csv
from pathlib import Path

import pandas as pd

from src.experiments.evaluate_downstream import evaluate_downstream

REPO_ROOT = Path(__file__).resolve().parents[2]
WORK_DIR = REPO_ROOT / "artifacts" / "multiagent" / "work"
OUTPUT = REPO_ROOT / "artifacts" / "multiagent" / "titanic_identifier_diagnostic.csv"
TARGET = "Survived"
IDENTIFIER_PREFIXES = ("Name_", "Ticket_", "Cabin_")
FIELDS = ("seed", "baseline", "baseline_n_features", "baseline_without_identifiers",
          "multiagent", "multiagent_n_features")


def _accuracy(path: Path, seed: int) -> float:
    result = evaluate_downstream(path, target=TARGET, task="classification", seed=seed)
    return float(result["accuracy"])


def _n_features(path: Path) -> int:
    frame = pd.read_csv(path, nrows=5)
    return int(frame.drop(columns=[TARGET]).select_dtypes(include="number").shape[1])


def run(work_dir: Path = WORK_DIR, output: Path = OUTPUT) -> list[dict[str, float]]:
    rows = []
    for run_dir in sorted(work_dir.glob("titanic_seed*"), key=lambda p: int(p.name[12:])):
        seed = int(run_dir.name[12:])
        baseline = run_dir / "baseline" / "04_encoded.csv"
        team = sorted((run_dir / "multiagent").glob("*.csv"))[-1]
        frame = pd.read_csv(baseline)
        identifiers = [c for c in frame.columns if c.startswith(IDENTIFIER_PREFIXES)]
        reduced = run_dir / "baseline_without_identifiers.csv"
        frame.drop(columns=identifiers).to_csv(reduced, index=False)
        rows.append({
            "seed": seed,
            "baseline": _accuracy(baseline, seed),
            "baseline_n_features": _n_features(baseline),
            "baseline_without_identifiers": _accuracy(reduced, seed),
            "multiagent": _accuracy(team, seed),
            "multiagent_n_features": _n_features(team),
        })
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(FIELDS))
        writer.writeheader()
        writer.writerows(rows)
    return rows


if __name__ == "__main__":
    table = pd.DataFrame(run())
    print(table.round(4).to_string(index=False))
    print(table.drop(columns=["seed"]).mean().round(4).to_dict())
