"""Consolida as métricas experimentais em tabelas-resumo para o TCC.

Lê os arquivos por execução (long/tidy) gravados pelo harness e produz
tabelas agregadas com ``n_obs``, ``mean``, ``std``, ``min`` e ``max`` por
grupo e métrica, em três eixos: software, qualidade dos dados e downstream.

Entradas (relativas à raiz do repositório):
    artifacts/metrics/runs/{dataset}_seed{seed}_data_metrics.csv
    artifacts/downstream/runs/{dataset}_seed{seed}_downstream_metrics.csv
    artifacts/metrics/software_metrics.csv        (estático por repositório)

Saídas:
    artifacts/metrics/summary_data_metrics_by_seed.csv
    artifacts/metrics/summary_data_metrics.csv
    artifacts/downstream/summary_downstream_metrics_by_seed.csv
    artifacts/downstream/summary_downstream_metrics.csv
    artifacts/downstream/paired_downstream_deltas.csv
    artifacts/metrics/summary_software_metrics.csv

Observação metodológica
------------------------
``n_obs`` deixa explícito sobre quantas observações cada estatística foi
calculada. O agregado NÃO inclui ``seed`` no groupby, de modo que ``n_obs``
reflete o número de sementes; com uma única semente, ``std`` fica indefinido
e ``min == max == mean`` — isso é esperado e não deve ser lido como robustez.

Uso:
    poetry run python -m src.experiments.consolidate_metrics
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]

RUNS_DATA_DIR = REPO_ROOT / "artifacts" / "metrics" / "runs"
RUNS_DOWNSTREAM_DIR = REPO_ROOT / "artifacts" / "downstream" / "runs"
SOFTWARE_CSV = REPO_ROOT / "artifacts" / "metrics" / "software_metrics.csv"

SUMMARY_DATA_BY_SEED_CSV = REPO_ROOT / "artifacts" / "metrics" / "summary_data_metrics_by_seed.csv"
SUMMARY_DATA_CSV = REPO_ROOT / "artifacts" / "metrics" / "summary_data_metrics.csv"
SUMMARY_DOWNSTREAM_BY_SEED_CSV = (
    REPO_ROOT / "artifacts" / "downstream" / "summary_downstream_metrics_by_seed.csv"
)
SUMMARY_DOWNSTREAM_CSV = REPO_ROOT / "artifacts" / "downstream" / "summary_downstream_metrics.csv"
PAIRED_DOWNSTREAM_CSV = REPO_ROOT / "artifacts" / "downstream" / "paired_downstream_deltas.csv"
SUMMARY_SOFTWARE_CSV = REPO_ROOT / "artifacts" / "metrics" / "summary_software_metrics.csv"

DATA_RUN_COLUMNS = ["dataset", "seed", "stage", "metric", "value", "timestamp_utc"]
DOWNSTREAM_RUN_COLUMNS = [
    "dataset",
    "seed",
    "scenario",
    "task",
    "metric",
    "value",
    "timestamp_utc",
]
_STAT_COLUMNS = ["n_obs", "mean", "std", "min", "max"]

# Software metrics (estático por componente, sem seed).
MCP_COMPONENTS = ("orchestrator_mcp", "mcp_servers")
SOFTWARE_METRICS = ("files", "loc", "sloc", "total_cc", "avg_cc", "direct_tool_imports")


def _load_runs(directory: Path, pattern: str, columns: list[str]) -> pd.DataFrame:
    """Carrega e concatena todos os CSVs por execução de um diretório."""
    files = sorted(directory.glob(pattern)) if directory.is_dir() else []
    frames = [pd.read_csv(path) for path in files]
    if not frames:
        return pd.DataFrame(columns=columns)
    return pd.concat(frames, ignore_index=True)


def aggregate_long(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    """Agrega ``value`` por ``group_cols`` em n_obs/mean/std/min/max.

    ``std`` usa ``ddof=1`` (amostral); fica indefinido quando ``n_obs < 2``.
    """
    if df.empty:
        return pd.DataFrame(columns=[*group_cols, *_STAT_COLUMNS])
    grouped = df.groupby(group_cols, sort=True)["value"]
    out = grouped.agg(
        n_obs="count",
        mean="mean",
        std="std",  # pandas usa ddof=1 por padrão
        min="min",
        max="max",
    ).reset_index()
    return out


def paired_downstream_deltas(df: pd.DataFrame) -> pd.DataFrame:
    """Diferenças pareadas baseline x MCP por dataset/seed/task/métrica."""
    columns = [
        "dataset",
        "seed",
        "task",
        "metric",
        "baseline_value",
        "mcp_value",
        "delta_mcp_minus_baseline",
    ]
    if df.empty:
        return pd.DataFrame(columns=columns)
    pivot = df.pivot_table(
        index=["dataset", "seed", "task", "metric"],
        columns="scenario",
        values="value",
        aggfunc="mean",
    ).reset_index()
    pivot["baseline_value"] = pivot["baseline"] if "baseline" in pivot.columns else pd.NA
    pivot["mcp_value"] = pivot["mcp"] if "mcp" in pivot.columns else pd.NA
    pivot["delta_mcp_minus_baseline"] = pivot["mcp_value"] - pivot["baseline_value"]
    return pivot[columns]


def summarize_software(df: pd.DataFrame) -> pd.DataFrame:
    """Compara baseline x arquitetura MCP por métrica de software.

    A abordagem ``mcp`` agrega ``orchestrator_mcp`` e ``mcp_servers``.
    """
    approach = df["component"].map(lambda c: "mcp" if c in MCP_COMPONENTS else "baseline")
    df = df.assign(approach=approach)
    long = df.melt(
        id_vars=["approach"],
        value_vars=[m for m in SOFTWARE_METRICS if m in df.columns],
        var_name="metric",
        value_name="value",
    )
    long["value"] = pd.to_numeric(long["value"], errors="coerce")
    return aggregate_long(long, ["approach", "metric"])


def consolidate() -> dict[str, Path]:
    """Lê os arquivos por execução, gera e grava as tabelas-resumo."""
    data_runs = _load_runs(RUNS_DATA_DIR, "*_data_metrics.csv", DATA_RUN_COLUMNS)
    downstream_runs = _load_runs(
        RUNS_DOWNSTREAM_DIR, "*_downstream_metrics.csv", DOWNSTREAM_RUN_COLUMNS
    )

    for path in (
        SUMMARY_DATA_BY_SEED_CSV,
        SUMMARY_DOWNSTREAM_BY_SEED_CSV,
    ):
        path.parent.mkdir(parents=True, exist_ok=True)

    data_by_seed = aggregate_long(data_runs, ["dataset", "seed", "stage", "metric"])
    data_agg = aggregate_long(data_runs, ["dataset", "stage", "metric"])
    down_by_seed = aggregate_long(
        downstream_runs, ["dataset", "seed", "task", "scenario", "metric"]
    )
    down_agg = aggregate_long(downstream_runs, ["dataset", "task", "scenario", "metric"])
    deltas = paired_downstream_deltas(downstream_runs)

    data_by_seed.to_csv(SUMMARY_DATA_BY_SEED_CSV, index=False)
    data_agg.to_csv(SUMMARY_DATA_CSV, index=False)
    down_by_seed.to_csv(SUMMARY_DOWNSTREAM_BY_SEED_CSV, index=False)
    down_agg.to_csv(SUMMARY_DOWNSTREAM_CSV, index=False)
    deltas.to_csv(PAIRED_DOWNSTREAM_CSV, index=False)

    outputs = {
        "data_by_seed": SUMMARY_DATA_BY_SEED_CSV,
        "data": SUMMARY_DATA_CSV,
        "downstream_by_seed": SUMMARY_DOWNSTREAM_BY_SEED_CSV,
        "downstream": SUMMARY_DOWNSTREAM_CSV,
        "paired_downstream_deltas": PAIRED_DOWNSTREAM_CSV,
    }

    if SOFTWARE_CSV.is_file():
        summarize_software(pd.read_csv(SOFTWARE_CSV)).to_csv(SUMMARY_SOFTWARE_CSV, index=False)
        outputs["software"] = SUMMARY_SOFTWARE_CSV

    return outputs


def main() -> None:
    outputs = consolidate()
    n_seeds = len({p.name.split("_seed")[-1] for p in RUNS_DATA_DIR.glob("*_data_metrics.csv")})
    print(f"Execuções consolidadas (sementes distintas em data/runs): {n_seeds}")
    for name, path in outputs.items():
        print(f"  {name}: {path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
