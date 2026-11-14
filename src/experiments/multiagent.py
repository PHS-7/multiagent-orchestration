"""Experimento da equipe de agentes: decisões por dataset e efeito nos dados.

Compara, sobre o MESMO dataset ruidoso e a mesma semente:

- ``baseline``: pipeline stateless de etapas fixas (mesma saída do plano fixo
  executado via MCP, conforme o experimento ``run_all``);
- ``multiagent``: equipe de agentes coordenada pelo supervisor, em que cada
  agente observa o dataset e decide o tratamento de cada coluna.

Para cada execução registra as decisões dos agentes (regra, ferramenta,
argumentos, colunas e justificativa), as passagens de trabalho, as métricas
estruturais da saída e o desempenho downstream. Como o baseline normaliza a
coluna alvo e a equipe a protege, erros de regressão são reportados também
divididos pela amplitude do alvo (``nmae``/``nrmse``), além do R².

Uso:
    poetry run python -m src.experiments.multiagent --dataset titanic --seeds 1-10
"""

import argparse
import asyncio
import csv
import json
import shutil
from pathlib import Path
from typing import Any

import pandas as pd
from scipy.stats import wilcoxon

from src.baseline.stateless_pipeline import run_stateless_baseline
from src.common.audit import utc_timestamp
from src.experiments.evaluate_downstream import DOWNSTREAM_METRIC_KEYS, evaluate_downstream
from src.experiments.generate_noise import generate_noise
from src.orchestrator.registry import connect_clients, load_server_configs
from src.orchestrator.supervisor import run_team
from src.orchestrator.team import load_team

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SERVERS_PATH = REPO_ROOT / "configs" / "mcp_servers.json"
DEFAULT_TEAM_PATH = REPO_ROOT / "configs" / "teams" / "default.json"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "artifacts" / "multiagent"

DATASETS = {
    "titanic": {"task": "classification", "target": "Survived"},
    "california": {"task": "regression", "target": "MedHouseVal"},
}
SCENARIOS = ("baseline", "multiagent")
RELATIVE_ERRORS = {"mae": "nmae", "rmse": "nrmse"}
# Métricas em que valores menores são melhores.
LOWER_IS_BETTER = {"mae", "rmse", "nmae", "nrmse"}

RUN_FIELDS = (
    "dataset", "seed", "scenario", "status", "n_rows", "n_columns", "n_numeric_columns",
    "n_missing", "n_duplicates", "tool_calls", "decisions", "handoffs", "max_attempt",
)
DECISION_FIELDS = (
    "dataset", "seed", "agent", "attempt", "iteration", "rule", "tool", "args",
    "n_selected", "selected", "rationale",
)
METRIC_FIELDS = ("dataset", "seed", "scenario", "metric", "value")
SUMMARY_FIELDS = (
    "dataset", "metric", "n_obs", "baseline_mean", "baseline_std", "multiagent_mean",
    "multiagent_std", "delta_mean", "delta_std", "delta_min", "delta_max",
    "seeds_multiagent_better", "wilcoxon_p",
)


# ---------------------------------------------------------------- execução


async def run_team_async(
    noisy_path: str | Path,
    output_dir: str | Path,
    *,
    protected_columns: list[str] | None = None,
    team_path: str | Path = DEFAULT_TEAM_PATH,
    servers_path: str | Path = DEFAULT_SERVERS_PATH,
    human_decision: str = "approve",
    thread_id: str = "equipe",
) -> dict[str, Any]:
    """Executa a equipe de agentes e devolve o estado final."""
    team = load_team(team_path)
    configs = load_server_configs(servers_path, cwd=REPO_ROOT)
    async with connect_clients(configs) as clients:
        return await run_team(
            clients,
            str(noisy_path),
            str(output_dir),
            team=team,
            context={"protected_columns": list(protected_columns or [])},
            human_decision=human_decision,
            thread_id=thread_id,
        )


def run_team_scenario(
    noisy_path: str | Path, output_dir: str | Path, **kwargs: Any
) -> dict[str, Any]:
    """Wrapper síncrono sobre :func:`run_team_async`."""
    return asyncio.run(run_team_async(noisy_path, output_dir, **kwargs))


def tool_operations(state: dict[str, Any]) -> list[str]:
    """Nomes das ferramentas invocadas pelos agentes (sem o prefixo do agente)."""
    return [op.split(":", 1)[1] for op in state.get("operations", []) if ":" in op]


# ----------------------------------------------------------------- medidas


def structural_metrics(path: str | Path) -> dict[str, int]:
    df = pd.read_csv(path)
    return {
        "n_rows": int(len(df)),
        "n_columns": int(df.shape[1]),
        "n_numeric_columns": int(df.select_dtypes(include="number").shape[1]),
        "n_missing": int(df.isna().sum().sum()),
        "n_duplicates": int(df.duplicated().sum()),
    }


def downstream_metrics(
    path: str | Path, *, target: str, task: str, seed: int
) -> dict[str, float]:
    """Métricas downstream; para regressão inclui erros relativos à amplitude."""
    result = evaluate_downstream(path, target=target, task=task, seed=seed)
    if "error" in result:
        raise RuntimeError(result["error"])
    metrics = {key: float(result[key]) for key in DOWNSTREAM_METRIC_KEYS[task]}
    if task == "regression":
        values = pd.read_csv(path, usecols=[target])[target]
        amplitude = float(values.max() - values.min()) or 1.0
        for absolute, relative in RELATIVE_ERRORS.items():
            metrics[relative] = metrics[absolute] / amplitude
    return metrics


def run_one(
    raw_path: str | Path,
    *,
    dataset: str,
    seed: int,
    task: str,
    target: str,
    work_root: Path,
    team_path: str | Path = DEFAULT_TEAM_PATH,
    servers_path: str | Path = DEFAULT_SERVERS_PATH,
) -> dict[str, Any]:
    """Roda baseline e equipe sobre o mesmo ruído; devolve linhas dos relatórios."""
    workdir = work_root / f"{dataset}_seed{seed}"
    if workdir.exists():
        shutil.rmtree(workdir)
    workdir.mkdir(parents=True)
    noisy = workdir / "noisy.csv"
    generate_noise(raw_path, noisy, seed=seed, dataset=dataset, protected_columns=[target])

    baseline = run_stateless_baseline(noisy, workdir / "baseline")
    state = run_team_scenario(
        noisy, workdir / "multiagent", protected_columns=[target],
        team_path=team_path, servers_path=servers_path, thread_id=f"{dataset}-seed{seed}",
    )
    if state["status"] != "completed":
        raise RuntimeError(f"equipe não concluiu ({dataset}, seed {seed}): {state['errors']}")

    outputs = {"baseline": baseline["output_path"], "multiagent": state["final_dataset_path"]}
    effort = {
        "baseline": {"tool_calls": len(baseline["details"]["operations"]), "decisions": 0,
                     "handoffs": 0, "max_attempt": 1, "status": baseline["status"]},
        "multiagent": {"tool_calls": len(tool_operations(state)),
                       "decisions": len(state["decisions"]),
                       "handoffs": len(state["handoffs"]),
                       "max_attempt": max(h["attempt"] for h in state["handoffs"]),
                       "status": state["status"]},
    }
    tag = {"dataset": dataset, "seed": seed}
    runs, metrics = [], []
    for scenario in SCENARIOS:
        runs.append({**tag, "scenario": scenario, **effort[scenario],
                     **structural_metrics(outputs[scenario])})
        values = downstream_metrics(outputs[scenario], target=target, task=task, seed=seed)
        metrics.extend(
            {**tag, "scenario": scenario, "metric": name, "value": value}
            for name, value in values.items()
        )
    decisions = [
        {**tag, "agent": d["agent"], "attempt": d["attempt"], "iteration": d["iteration"],
         "rule": d["rule"], "tool": d["tool"],
         "args": json.dumps({k: v for k, v in d["args"].items() if k != "columns"},
                            ensure_ascii=False),
         "n_selected": len(d["selected"] or []), "selected": ";".join(d["selected"] or []),
         "rationale": d["rationale"]}
        for d in state["decisions"]
    ]
    (workdir / "team_state.json").write_text(
        json.dumps({k: state[k] for k in ("status", "operations", "decisions", "handoffs",
                                            "human_reviews", "errors", "final_dataset_path")},
                   indent=2, ensure_ascii=False), encoding="utf-8")
    return {"runs": runs, "metrics": metrics, "decisions": decisions}


def summarize(metrics: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Resumo pareado por dataset e métrica (equipe menos baseline)."""
    frame = pd.DataFrame(metrics)
    wide = frame.pivot_table(index=["dataset", "metric", "seed"], columns="scenario",
                             values="value").reset_index()
    wide["delta"] = wide["multiagent"] - wide["baseline"]
    rows = []
    for (dataset, metric), group in wide.groupby(["dataset", "metric"]):
        delta = group["delta"]
        better = (delta < 0).sum() if metric in LOWER_IS_BETTER else (delta > 0).sum()
        p_value = None
        if len(delta) >= 2 and (delta != 0).any():
            p_value = float(wilcoxon(group["multiagent"], group["baseline"]).pvalue)
        rows.append({
            "dataset": dataset, "metric": metric, "n_obs": int(len(group)),
            "baseline_mean": float(group["baseline"].mean()),
            "baseline_std": float(group["baseline"].std()),
            "multiagent_mean": float(group["multiagent"].mean()),
            "multiagent_std": float(group["multiagent"].std()),
            "delta_mean": float(delta.mean()), "delta_std": float(delta.std()),
            "delta_min": float(delta.min()), "delta_max": float(delta.max()),
            "seeds_multiagent_better": int(better), "wilcoxon_p": p_value,
        })
    return rows


def _merge_csv(path: Path, fields: tuple[str, ...], rows: list[dict[str, Any]],
               datasets: set[str]) -> list[dict[str, Any]]:
    """Regrava o CSV substituindo as linhas dos datasets reexecutados."""
    kept: list[dict[str, Any]] = []
    if path.is_file():
        with path.open(newline="", encoding="utf-8") as handle:
            kept = [row for row in csv.DictReader(handle) if row["dataset"] not in datasets]
    merged = kept + rows
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(merged)
    return merged


def run_experiment(
    raw_path: str | Path,
    *,
    dataset: str,
    seeds: list[int],
    task: str,
    target: str,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    team_path: str | Path = DEFAULT_TEAM_PATH,
    servers_path: str | Path = DEFAULT_SERVERS_PATH,
) -> dict[str, Any]:
    out = Path(output_dir)
    collected: dict[str, list[dict[str, Any]]] = {"runs": [], "metrics": [], "decisions": []}
    for seed in seeds:
        result = run_one(raw_path, dataset=dataset, seed=seed, task=task, target=target,
                         work_root=out / "work", team_path=team_path, servers_path=servers_path)
        for key, rows in result.items():
            collected[key].extend(rows)

    only = {dataset}
    _merge_csv(out / "runs.csv", RUN_FIELDS, collected["runs"], only)
    _merge_csv(out / "decisions.csv", DECISION_FIELDS, collected["decisions"], only)
    all_metrics = _merge_csv(out / "metrics.csv", METRIC_FIELDS, collected["metrics"], only)
    for row in all_metrics:
        row["value"], row["seed"] = float(row["value"]), int(row["seed"])
    summary = summarize(all_metrics)
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(SUMMARY_FIELDS))
        writer.writeheader()
        writer.writerows(summary)
    report = {"experiment": "multiagent", "dataset": dataset, "seeds": seeds,
              "timestamp_utc": utc_timestamp(), "team_path": str(team_path),
              "summary": [row for row in summary if row["dataset"] == dataset]}
    (out / f"multiagent_{dataset}.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def _parse_seeds(text: str) -> list[int]:
    if "-" in text:
        first, last = text.split("-", 1)
        return list(range(int(first), int(last) + 1))
    return [int(part) for part in text.split(",")]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Experimento da equipe de agentes")
    parser.add_argument("--dataset", default="titanic", choices=sorted(DATASETS))
    parser.add_argument("--seeds", default="1-10", help="ex.: 1-10 ou 1,2,3")
    parser.add_argument("--input", help="CSV bruto (padrão: datasets/raw/<dataset>.csv)")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--team", default=str(DEFAULT_TEAM_PATH))
    args = parser.parse_args(argv)
    meta = DATASETS[args.dataset]
    raw = args.input or str(REPO_ROOT / "datasets" / "raw" / f"{args.dataset}.csv")
    report = run_experiment(raw, dataset=args.dataset, seeds=_parse_seeds(args.seeds),
                            task=meta["task"], target=meta["target"],
                            output_dir=args.output_dir, team_path=args.team)
    for row in report["summary"]:
        print(f"{row['dataset']:<11}{row['metric']:<10} base={row['baseline_mean']:.4f} "
              f"equipe={row['multiagent_mean']:.4f} delta={row['delta_mean']:+.4f} "
              f"melhor em {row['seeds_multiagent_better']}/{row['n_obs']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
