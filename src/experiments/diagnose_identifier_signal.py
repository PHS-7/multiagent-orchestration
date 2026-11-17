"""Diagnóstico pós-hoc: de onde vem a vantagem do baseline no Titanic.

O baseline codifica (one-hot) nome, bilhete e cabine; a equipe de agentes não.
``diagnose_identifiers`` mostrou que parte da diferença de acurácia vem dessas
colunas. Este script testa duas explicações para esse efeito, reavaliando
variantes das saídas já produzidas (mesmo modelo e mesma partição por semente):

1. *grupos compartilhados*: indicadoras de um bilhete ou cabine presentes em
   mais de uma linha permitem ao modelo aprender o destino de um grupo. Se
   for essa a causa, manter só as indicadoras compartilhadas preserva o ganho
   e manter só as de valor único não o preserva;
2. *cabine informada*: no baseline, o valor ausente de cabine vira uma linha
   de zeros, o que equivale a uma variável "cabine informada". Se for essa a
   causa, uma única coluna com essa informação recupera o ganho, inclusive na
   saída da equipe de agentes (que imputa a cabine com uma constante).

Requer as saídas de ``src.experiments.multiagent`` em
``artifacts/multiagent/work``.

Uso:
    poetry run python -m src.experiments.diagnose_identifier_signal
"""

import csv
import json
from pathlib import Path

import pandas as pd
from scipy.stats import wilcoxon

from src.experiments.evaluate_downstream import evaluate_downstream

REPO_ROOT = Path(__file__).resolve().parents[2]
WORK_DIR = REPO_ROOT / "artifacts" / "multiagent" / "work"
OUTPUT_DIR = REPO_ROOT / "artifacts" / "multiagent"
TARGET = "Survived"
PREFIXES = ("Name_", "Ticket_", "Cabin_")
CABIN_FILL = "desconhecido"
VARIANTS = (
    "baseline", "baseline_sem_identificadores", "baseline_sem_nome", "baseline_sem_bilhete",
    "baseline_sem_cabine", "baseline_so_compartilhadas", "baseline_so_unicas",
    "baseline_sem_ident_mais_cabine_informada", "multiagente",
    "multiagente_mais_cabine_informada",
)


def _accuracy(frame: pd.DataFrame, scratch: Path, seed: int) -> float:
    frame.to_csv(scratch, index=False)
    result = evaluate_downstream(scratch, target=TARGET, task="classification", seed=seed)
    return float(result["accuracy"])


def diagnose_seed(run_dir: Path, seed: int) -> dict[str, float]:
    base = pd.read_csv(run_dir / "baseline" / "04_encoded.csv")
    team = pd.read_csv(sorted((run_dir / "multiagent").glob("*.csv"))[-1])
    scratch = run_dir / "diagnostic_variant.csv"

    identifiers = [c for c in base.columns if c.startswith(PREFIXES)]
    counts = base[identifiers].sum()
    shared = [c for c in identifiers if counts[c] >= 2]
    unique = [c for c in identifiers if counts[c] < 2]
    cabin = [c for c in identifiers if c.startswith("Cabin_")]
    without = base.drop(columns=identifiers)

    frames = {
        "baseline": base,
        "baseline_sem_identificadores": without,
        "baseline_sem_nome": base.drop(columns=[c for c in identifiers if c.startswith("Name_")]),
        "baseline_sem_bilhete": base.drop(
            columns=[c for c in identifiers if c.startswith("Ticket_")]),
        "baseline_sem_cabine": base.drop(columns=cabin),
        "baseline_so_compartilhadas": base.drop(columns=unique),
        "baseline_so_unicas": base.drop(columns=shared),
        "baseline_sem_ident_mais_cabine_informada": without.assign(
            cabine_informada=(base[cabin].sum(axis=1) > 0).astype(int)),
        "multiagente": team,
        "multiagente_mais_cabine_informada": team.assign(
            cabine_informada=(team["Cabin"] != CABIN_FILL).astype(int)),
    }
    row: dict[str, float] = {"seed": seed, "n_identificadoras": len(identifiers),
                             "n_compartilhadas": len(shared), "n_unicas": len(unique)}
    for name, frame in frames.items():
        row[name] = _accuracy(frame, scratch, seed)
    scratch.unlink(missing_ok=True)
    return row


def run(work_dir: Path = WORK_DIR, output_dir: Path = OUTPUT_DIR) -> dict[str, object]:
    rows = [
        diagnose_seed(run_dir, int(run_dir.name[12:]))
        for run_dir in sorted(work_dir.glob("titanic_seed*"), key=lambda p: int(p.name[12:]))
    ]
    table = pd.DataFrame(rows)
    with (output_dir / "titanic_identifier_signal.csv").open(
            "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(table.columns))
        writer.writeheader()
        writer.writerows(rows)

    summary = []
    for name in VARIANTS:
        delta = table[name] - table["baseline"]
        p_value = None
        if (delta != 0).any():
            p_value = float(wilcoxon(table[name], table["baseline"]).pvalue)
        summary.append({"variant": name, "accuracy_mean": float(table[name].mean()),
                        "accuracy_std": float(table[name].std()),
                        "delta_vs_baseline": float(delta.mean()), "wilcoxon_p": p_value})
    report = {
        "n_seeds": int(len(table)),
        "identifier_columns_mean": float(table["n_identificadoras"].mean()),
        "shared_columns_mean": float(table["n_compartilhadas"].mean()),
        "unique_columns_mean": float(table["n_unicas"].mean()),
        "summary": summary,
    }
    (output_dir / "titanic_identifier_signal.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


if __name__ == "__main__":
    result = run()
    print(f"indicadoras: {result['identifier_columns_mean']:.0f} "
          f"(compartilhadas {result['shared_columns_mean']:.0f}, "
          f"únicas {result['unique_columns_mean']:.0f})")
    for item in result["summary"]:
        p = "" if item["wilcoxon_p"] is None else f" p={item['wilcoxon_p']:.3f}"
        print(f"{item['variant']:<44}{item['accuracy_mean']:.4f} "
              f"({item['delta_vs_baseline']:+.4f}){p}")
