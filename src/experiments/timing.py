"""Tempo de execução dos três cenários sobre o mesmo dataset ruidoso.

Mede o tempo de relógio (``time.perf_counter``) de:

- ``baseline``: pipeline stateless de etapas fixas, no mesmo processo;
- ``plano_fixo``: orquestrador executando o plano fixo via MCP;
- ``multiagente``: equipe de agentes coordenada pelo supervisor via MCP.

Nos dois cenários com MCP o tempo é separado em ``connect_s`` (iniciar os
processos dos servidores e abrir as sessões), ``run_s`` (descoberta das
ferramentas e execução do grafo) e ``total_s`` (inclui o encerramento dos
servidores). Ambos persistem checkpoints em SQLite, como nos experimentos de
governança. Os valores dependem da máquina e servem apenas para comparar os
cenários entre si.

Uso:
    poetry run python -m src.experiments.timing --seeds 1-10
"""

import argparse
import asyncio
import csv
import json
import platform
import shutil
import time
from pathlib import Path
from typing import Any

import pandas as pd

from src.baseline.stateless_pipeline import run_stateless_baseline
from src.common.audit import utc_timestamp
from src.experiments.generate_noise import generate_noise
from src.experiments.multiagent import DATASETS, _parse_seeds
from src.orchestrator.checkpoints import SqliteCheckpointSaver
from src.orchestrator.graph import run_orchestrator
from src.orchestrator.plan import load_plan
from src.orchestrator.registry import connect_clients, load_server_configs
from src.orchestrator.supervisor import run_team
from src.orchestrator.team import load_team

REPO_ROOT = Path(__file__).resolve().parents[2]
SERVERS_PATH = REPO_ROOT / "configs" / "mcp_servers.json"
PLAN_PATH = REPO_ROOT / "configs" / "pipelines" / "default.json"
TEAM_PATH = REPO_ROOT / "configs" / "teams" / "default.json"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "artifacts" / "timing"
FIELDS = ("dataset", "seed", "scenario", "status", "tool_calls", "connect_s", "run_s",
          "total_s")
SUMMARY_FIELDS = ("dataset", "scenario", "n_obs", "tool_calls", "connect_mean_s",
                  "run_mean_s", "total_mean_s", "total_std_s", "total_min_s", "total_max_s",
                  "ratio_to_baseline")


def time_baseline(noisy: Path, workdir: Path) -> dict[str, Any]:
    start = time.perf_counter()
    report = run_stateless_baseline(noisy, workdir)
    elapsed = time.perf_counter() - start
    return {"status": report["status"], "tool_calls": len(report["details"]["operations"]),
            "connect_s": 0.0, "run_s": elapsed, "total_s": elapsed}


async def _time_mcp(noisy: Path, workdir: Path, *, mode: str, target: str) -> dict[str, Any]:
    workdir.mkdir(parents=True, exist_ok=True)
    saver = SqliteCheckpointSaver(workdir / "checkpoints.sqlite")
    configs = load_server_configs(SERVERS_PATH, cwd=REPO_ROOT)
    start = time.perf_counter()
    async with connect_clients(configs) as clients:
        connected = time.perf_counter()
        if mode == "plano_fixo":
            state = await run_orchestrator(
                clients, str(noisy), str(workdir), plan=load_plan(PLAN_PATH),
                thread_id="tempo", checkpointer=saver,
            )
            calls = len(state.get("reports", []))
        else:
            state = await run_team(
                clients, str(noisy), str(workdir), team=load_team(TEAM_PATH),
                context={"protected_columns": [target]}, thread_id="tempo",
                checkpointer=saver,
            )
            calls = sum(1 for op in state.get("operations", []) if ":" in op)
        finished = time.perf_counter()
    end = time.perf_counter()
    return {"status": state.get("status"), "tool_calls": calls,
            "connect_s": connected - start, "run_s": finished - connected,
            "total_s": end - start}


def run_one(raw_path: Path, *, dataset: str, seed: int, target: str,
            work_root: Path) -> list[dict[str, Any]]:
    workdir = work_root / f"{dataset}_seed{seed}"
    if workdir.exists():
        shutil.rmtree(workdir)
    workdir.mkdir(parents=True)
    noisy = workdir / "noisy.csv"
    generate_noise(raw_path, noisy, seed=seed, dataset=dataset, protected_columns=[target])
    measures = {
        "baseline": time_baseline(noisy, workdir / "baseline"),
        "plano_fixo": asyncio.run(
            _time_mcp(noisy, workdir / "plano_fixo", mode="plano_fixo", target=target)),
        "multiagente": asyncio.run(
            _time_mcp(noisy, workdir / "multiagente", mode="multiagente", target=target)),
    }
    return [{"dataset": dataset, "seed": seed, "scenario": scenario, **values}
            for scenario, values in measures.items()]


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    frame = pd.DataFrame(rows)
    summary = []
    for dataset, by_dataset in frame.groupby("dataset", sort=False):
        base = by_dataset.loc[by_dataset["scenario"] == "baseline", "total_s"].mean()
        for scenario, group in by_dataset.groupby("scenario", sort=False):
            summary.append({
                "dataset": dataset, "scenario": scenario, "n_obs": int(len(group)),
                "tool_calls": int(group["tool_calls"].iloc[0]),
                "connect_mean_s": float(group["connect_s"].mean()),
                "run_mean_s": float(group["run_s"].mean()),
                "total_mean_s": float(group["total_s"].mean()),
                "total_std_s": float(group["total_s"].std()),
                "total_min_s": float(group["total_s"].min()),
                "total_max_s": float(group["total_s"].max()),
                "ratio_to_baseline": float(group["total_s"].mean() / base),
            })
    return summary


def _write_csv(path: Path, fields: tuple[str, ...], rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(rows)


def run_experiment(seeds: list[int], *, datasets: list[str],
                   output_dir: str | Path = DEFAULT_OUTPUT_DIR) -> list[dict[str, Any]]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for dataset in datasets:
        raw = REPO_ROOT / "datasets" / "raw" / f"{dataset}.csv"
        target = DATASETS[dataset]["target"]
        # Execução de aquecimento, descartada (importações e cache de disco).
        run_one(raw, dataset=dataset, seed=seeds[0], target=target, work_root=out / "work")
        for seed in seeds:
            rows.extend(run_one(raw, dataset=dataset, seed=seed, target=target,
                                work_root=out / "work"))
    summary = summarize(rows)
    _write_csv(out / "timing.csv", FIELDS, rows)
    _write_csv(out / "summary.csv", SUMMARY_FIELDS, summary)
    (out / "timing.json").write_text(
        json.dumps({"experiment": "timing", "timestamp_utc": utc_timestamp(), "seeds": seeds,
                    "machine": {"platform": platform.platform(),
                                "processor": platform.processor(),
                                "python": platform.python_version()},
                    "summary": summary}, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Tempo de execução por cenário")
    parser.add_argument("--seeds", default="1-10")
    parser.add_argument("--datasets", default="titanic,california")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    args = parser.parse_args(argv)
    summary = run_experiment(_parse_seeds(args.seeds), datasets=args.datasets.split(","),
                             output_dir=args.output_dir)
    for row in summary:
        print(f"{row['dataset']:<11}{row['scenario']:<12}chamadas={row['tool_calls']:<3}"
              f"conexão={row['connect_mean_s']:.2f}s execução={row['run_mean_s']:.2f}s "
              f"total={row['total_mean_s']:.2f}±{row['total_std_s']:.2f}s "
              f"({row['ratio_to_baseline']:.1f}x)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
