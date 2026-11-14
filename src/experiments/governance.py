"""Experimento de governança: pausa HITL real, checkpoint durável e retomada.

Avalia, no cenário MCP + LangGraph, os mecanismos de governança previstos na
metodologia: persistência de estado, retomada por *checkpoint* e registro
auditável das decisões humanas. Cada cenário roda em **dois processos
distintos** do sistema operacional:

1. ``start``: executa o plano até o ponto de revisão humana, onde o grafo pausa
   (``interrupt``). O estado fica num checkpoint em SQLite; os servidores MCP
   são encerrados e o processo termina.
2. ``resume``: um processo novo reabre o checkpoint, reconecta os servidores
   MCP e retoma a execução com a decisão do revisor.

Cenários (``run``):

- ``G0_referencia``: execução sem pausa (decisão simulada ``approve``), usada
  como referência do resultado esperado;
- ``G1_pausa_aprovacao``: pausa, troca de processo e retomada com aprovação;
- ``G2_pausa_rejeicao``: pausa, troca de processo e retomada com rejeição.

Medidas por cenário: checkpoints persistidos na pausa, operações executadas
antes e depois da retomada, operações reexecutadas, preservação byte a byte dos
artefatos anteriores à pausa, equivalência da saída final com a referência e
completude do registro de auditoria. O baseline *stateless* não possui ponto de
pausa nem estado persistido; para ele registra-se apenas o custo de recomeçar
(todas as operações são executadas de novo).

Uso:
    poetry run python -m src.experiments.governance run --dataset titanic --seed 42
"""

import argparse
import asyncio
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from src.baseline.stateless_pipeline import run_stateless_baseline
from src.common.audit import utc_timestamp
from src.experiments.generate_noise import generate_noise
from src.orchestrator.checkpoints import SqliteCheckpointSaver
from src.orchestrator.graph import run_orchestrator
from src.orchestrator.plan import STEP_HUMAN_REVIEW, load_plan
from src.orchestrator.registry import connect_clients, load_server_configs
from src.orchestrator.state import APPROVE, PENDING, REJECT
from src.orchestrator.supervisor import run_team
from src.orchestrator.team import load_team

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SERVERS_PATH = REPO_ROOT / "configs" / "mcp_servers.json"
DEFAULT_PLAN_PATH = REPO_ROOT / "configs" / "pipelines" / "default.json"
DEFAULT_TEAM_PATH = REPO_ROOT / "configs" / "teams" / "default.json"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "artifacts" / "governance"
MODE_PLAN = "plan"
MODE_TEAM = "team"

CHECKPOINT_DB = "langgraph_checkpoints.sqlite"
PHASE_START = "phase_start.json"
PHASE_RESUME = "phase_resume.json"

DATASETS = {
    "titanic": {"target": "Survived"},
    "california": {"target": "MedHouseVal"},
}

CSV_COLUMNS = [
    "mode",
    "scenario",
    "dataset",
    "seed",
    "paused",
    "process_restarted",
    "checkpoints_at_pause",
    "checkpoints_final",
    "operations_before_pause",
    "operations_after_resume",
    "operations_reexecuted",
    "decisions_before_pause",
    "decisions_after_resume",
    "artifacts_before_pause_preserved",
    "final_status",
    "human_decision",
    "review_logged",
    "tool_reports",
    "tool_reports_with_timestamp",
    "output_equals_reference",
    "output_sha256",
]


# ------------------------------------------------------------- utilitários


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def snapshot_artifacts(workdir: Path) -> dict[str, dict[str, Any]]:
    """Hash e instante de modificação de cada CSV produzido em ``workdir``."""
    return {
        path.name: {"sha256": _sha256(path), "mtime_ns": path.stat().st_mtime_ns}
        for path in sorted(workdir.glob("*.csv"))
    }


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def _phase_report(state: dict[str, Any], workdir: Path, thread_id: str) -> dict[str, Any]:
    saver = SqliteCheckpointSaver(workdir / CHECKPOINT_DB)
    return {
        "pid": os.getpid(),
        "timestamp_utc": utc_timestamp(),
        "thread_id": thread_id,
        "status": state.get("status"),
        "step_index": state.get("step_index"),
        "operations": state.get("operations", []),
        "human_decision": state.get("human_decision"),
        "human_reviews": state.get("human_reviews", []),
        "decisions": state.get("decisions", []),
        "handoffs": state.get("handoffs", []),
        "interrupts": state.get("interrupts", []),
        "errors": state.get("errors", []),
        "final_dataset_path": state.get("final_dataset_path"),
        "tool_reports": state.get("reports", []),
        "checkpoints_persisted": saver.count(thread_id),
        "artifacts": snapshot_artifacts(workdir),
    }


# ------------------------------------------------------------------- fases


async def _execute(
    workdir: Path,
    *,
    thread_id: str,
    plan_path: Path,
    servers_path: Path,
    input_path: str = "",
    human_decision: str = PENDING,
    resume: Any = None,
    team_path: Path | None = None,
    protected_columns: list[str] | None = None,
) -> dict[str, Any]:
    configs = load_server_configs(servers_path, cwd=REPO_ROOT)
    saver = SqliteCheckpointSaver(workdir / CHECKPOINT_DB)
    async with connect_clients(configs) as clients:
        if team_path is not None:
            return await run_team(
                clients,
                input_path,
                str(workdir),
                team=load_team(team_path),
                context={"protected_columns": list(protected_columns or [])},
                human_decision=human_decision,
                thread_id=thread_id,
                checkpointer=saver,
                resume=resume,
            )
        plan = load_plan(plan_path)
        return await run_orchestrator(
            clients,
            input_path,
            str(workdir),
            plan=plan,
            human_decision=human_decision,
            thread_id=thread_id,
            checkpointer=saver,
            resume=resume,
        )


def start_run(
    input_path: str | Path,
    workdir: str | Path,
    *,
    thread_id: str,
    human_decision: str = PENDING,
    plan_path: str | Path = DEFAULT_PLAN_PATH,
    servers_path: str | Path = DEFAULT_SERVERS_PATH,
    team_path: str | Path | None = None,
    protected_columns: list[str] | None = None,
) -> dict[str, Any]:
    """Inicia a execução; com ``pending`` ela para no ponto de revisão humana.

    Com ``team_path`` executa a equipe de agentes (supervisor); sem ele, o
    plano declarativo.
    """
    work = Path(workdir)
    work.mkdir(parents=True, exist_ok=True)
    state = asyncio.run(
        _execute(
            work,
            thread_id=thread_id,
            plan_path=Path(plan_path),
            servers_path=Path(servers_path),
            input_path=str(input_path),
            human_decision=human_decision,
            team_path=Path(team_path) if team_path else None,
            protected_columns=protected_columns,
        )
    )
    report = _phase_report(state, work, thread_id)
    _write_json(work / PHASE_START, report)
    return report


def resume_run(
    workdir: str | Path,
    *,
    thread_id: str,
    decision: str,
    reviewer: str,
    comment: str = "",
    plan_path: str | Path = DEFAULT_PLAN_PATH,
    servers_path: str | Path = DEFAULT_SERVERS_PATH,
    team_path: str | Path | None = None,
) -> dict[str, Any]:
    """Retoma, a partir do checkpoint em disco, uma execução pausada."""
    work = Path(workdir)
    state = asyncio.run(
        _execute(
            work,
            thread_id=thread_id,
            plan_path=Path(plan_path),
            servers_path=Path(servers_path),
            resume={"decision": decision, "reviewer": reviewer, "comment": comment},
            team_path=Path(team_path) if team_path else None,
        )
    )
    report = _phase_report(state, work, thread_id)
    _write_json(work / PHASE_RESUME, report)
    return report


# ------------------------------------------------------------- experimento


def _run_phase_subprocess(arguments: list[str]) -> None:
    """Executa uma fase em um processo novo do interpretador corrente."""
    completed = subprocess.run(
        [sys.executable, "-m", "src.experiments.governance", *arguments],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"fase {arguments[0]} falhou (código {completed.returncode}):\n"
            f"{completed.stderr[-2000:]}"
        )


def _review_step_position(plan_path: Path) -> tuple[int, int]:
    """(operações de ferramenta antes da revisão, total de ferramentas)."""
    steps = load_plan(plan_path).to_state()
    tools_before = 0
    for step in steps:
        if step["type"] == STEP_HUMAN_REVIEW:
            break
        tools_before += 1
    total_tools = sum(1 for step in steps if step["type"] != STEP_HUMAN_REVIEW)
    return tools_before, total_tools


def summarize_paused_scenario(
    name: str,
    start: dict[str, Any],
    resume: dict[str, Any],
    *,
    reference_sha256: str | None,
) -> dict[str, Any]:
    """Deriva as medidas de governança de um cenário com pausa e retomada."""
    before = start["operations"]
    final = resume["operations"]
    after = final[len(before):]
    reviews = resume["human_reviews"]
    reports = resume["tool_reports"]
    preserved = all(
        resume["artifacts"].get(filename) == info
        for filename, info in start["artifacts"].items()
    )
    final_path = resume.get("final_dataset_path")
    output_sha = _sha256(Path(final_path)) if final_path else None
    review_logged = bool(reviews) and all(
        review.get("decision") and review.get("timestamp") and review.get("reviewer")
        for review in reviews
    )
    return {
        "scenario": name,
        "paused": start["status"] == "awaiting_human_review",
        "process_restarted": start["pid"] != resume["pid"],
        "checkpoints_at_pause": start["checkpoints_persisted"],
        "checkpoints_final": resume["checkpoints_persisted"],
        "operations_before_pause": len(before),
        "operations_after_resume": len(after),
        # Operações anteriores à pausa que voltaram a ser executadas.
        "operations_reexecuted": 0 if final[: len(before)] == before else len(before),
        "decisions_before_pause": len(start.get("decisions", [])),
        "decisions_after_resume": len(resume.get("decisions", []))
        - len(start.get("decisions", [])),
        "artifacts_before_pause_preserved": preserved,
        "final_status": resume["status"],
        "human_decision": resume["human_decision"],
        "review_logged": review_logged,
        "human_reviews": reviews,
        "tool_reports": len(reports),
        "tool_reports_with_timestamp": sum(1 for r in reports if r.get("timestamp")),
        "output_equals_reference": (
            output_sha == reference_sha256 if reference_sha256 else None
        ),
        "output_sha256": output_sha,
        "operations": final,
        "artifacts_final": sorted(resume["artifacts"]),
    }


def run_experiment(
    input_path: str | Path,
    *,
    dataset: str,
    seed: int,
    target: str,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    plan_path: str | Path = DEFAULT_PLAN_PATH,
    servers_path: str | Path = DEFAULT_SERVERS_PATH,
    team_path: str | Path | None = None,
) -> dict[str, Any]:
    """Roda G0, G1 e G2 e grava ``governance.{json,csv}`` em ``output_dir``.

    Com ``team_path`` os cenários usam a equipe de agentes e a pausa ocorre na
    passagem de trabalho entre agentes; sem ele, usam o plano declarativo.
    """
    out = Path(output_dir)
    mode = MODE_TEAM if team_path else MODE_PLAN
    work_root = out / "work" / f"{mode}_{dataset}_seed{seed}"
    if work_root.exists():
        shutil.rmtree(work_root)
    work_root.mkdir(parents=True)

    noisy = work_root / "noisy.csv"
    generate_noise(input_path, noisy, seed=seed, dataset=dataset, protected_columns=[target])
    common = ["--plan", str(plan_path), "--servers", str(servers_path)]
    if team_path:
        common += ["--team", str(team_path), "--protected", target]

    # G0: referência sem pausa (decisão simulada), também em processo próprio.
    ref_dir = work_root / "G0_referencia"
    _run_phase_subprocess(
        ["start", "--input", str(noisy), "--workdir", str(ref_dir),
         "--thread-id", "g0", "--human-decision", APPROVE, *common]
    )
    reference = json.loads((ref_dir / PHASE_START).read_text(encoding="utf-8"))
    reference_sha = _sha256(Path(reference["final_dataset_path"]))

    scenarios: list[dict[str, Any]] = [
        {
            "scenario": "G0_referencia",
            "paused": False,
            "process_restarted": False,
            "checkpoints_at_pause": None,
            "checkpoints_final": reference["checkpoints_persisted"],
            "operations_before_pause": None,
            "operations_after_resume": None,
            "operations_reexecuted": 0,
            "decisions_before_pause": None,
            "decisions_after_resume": None,
            "artifacts_before_pause_preserved": None,
            "final_status": reference["status"],
            "human_decision": reference["human_decision"],
            "review_logged": bool(reference["human_reviews"]),
            "human_reviews": reference["human_reviews"],
            "tool_reports": len(reference["tool_reports"]),
            "tool_reports_with_timestamp": sum(
                1 for r in reference["tool_reports"] if r.get("timestamp")
            ),
            "output_equals_reference": True,
            "output_sha256": reference_sha,
            "operations": reference["operations"],
            "artifacts_final": sorted(reference["artifacts"]),
        }
    ]

    paused_cases = [
        ("G1_pausa_aprovacao", APPROVE, "Dados imputados conferidos; pode prosseguir."),
        ("G2_pausa_rejeicao", REJECT, "Imputação por média inadequada; interromper."),
    ]
    for name, decision, comment in paused_cases:
        workdir = work_root / name
        thread_id = name.lower()
        _run_phase_subprocess(
            ["start", "--input", str(noisy), "--workdir", str(workdir),
             "--thread-id", thread_id, *common]
        )
        _run_phase_subprocess(
            ["resume", "--workdir", str(workdir), "--thread-id", thread_id,
             "--decision", decision, "--reviewer", "revisor-experimento",
             "--comment", comment, *common]
        )
        start = json.loads((workdir / PHASE_START).read_text(encoding="utf-8"))
        resume = json.loads((workdir / PHASE_RESUME).read_text(encoding="utf-8"))
        # Só a aprovação deve reproduzir a saída da referência.
        scenarios.append(
            summarize_paused_scenario(name, start, resume, reference_sha256=reference_sha)
        )

    # Baseline: sem ponto de pausa nem estado; interromper implica recomeçar.
    tools_before_review, total_tools = _review_step_position(Path(plan_path))
    baseline_dir = work_root / "baseline"
    baseline_report = run_stateless_baseline(noisy, baseline_dir)
    baseline = {
        "scenario": "baseline",
        "supports_pause": False,
        "persisted_state": False,
        "operations_full_run": len(baseline_report["details"]["operations"]),
        # Retomar no ponto equivalente à revisão exige refazer as etapas anteriores.
        "operations_reexecuted_on_restart": tools_before_review,
        "human_decision_logged": False,
        "output_equals_reference": _sha256(Path(baseline_report["output_path"]))
        == reference_sha,
    }

    for scenario in scenarios:
        scenario["mode"] = mode
    result = {
        "experiment": "governance",
        "mode": mode,
        "team_path": str(team_path) if team_path else None,
        "dataset": dataset,
        "seed": seed,
        "timestamp_utc": utc_timestamp(),
        "plan_path": str(plan_path),
        "tool_steps_before_review": tools_before_review,
        "tool_steps_total": total_tools,
        "scenarios": scenarios,
        "baseline": baseline,
    }
    _write_json(out / f"governance_{mode}_{dataset}_seed{seed}.json", result)
    _append_csv(out / "governance.csv", scenarios, dataset=dataset, seed=seed, mode=mode)
    return result


def _append_csv(
    path: Path, scenarios: list[dict[str, Any]], *, dataset: str, seed: int, mode: str
) -> None:
    """Regrava ``governance.csv`` substituindo as linhas deste modo/dataset/seed."""
    rows: list[dict[str, Any]] = []
    if path.is_file():
        with path.open(newline="", encoding="utf-8") as handle:
            rows = [
                row
                for row in csv.DictReader(handle)
                if not (
                    row.get("mode") == mode
                    and row["dataset"] == dataset
                    and row["seed"] == str(seed)
                )
            ]
    for scenario in scenarios:
        row = {column: scenario.get(column) for column in CSV_COLUMNS}
        row.update({"dataset": dataset, "seed": seed, "mode": mode})
        rows.append(row)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


# --------------------------------------------------------------------- CLI


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--plan", default=str(DEFAULT_PLAN_PATH))
    parser.add_argument("--servers", default=str(DEFAULT_SERVERS_PATH))
    parser.add_argument("--team", help="equipe de agentes (omitido: plano declarativo)")
    parser.add_argument("--protected", action="append", default=[],
                        help="coluna protegida informada aos agentes (repetível)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Experimento de governança (HITL)")
    sub = parser.add_subparsers(dest="command", required=True)

    start = sub.add_parser("start", help="executa até o ponto de revisão humana")
    start.add_argument("--input", required=True)
    start.add_argument("--workdir", required=True)
    start.add_argument("--thread-id", required=True)
    start.add_argument("--human-decision", default=PENDING, choices=[PENDING, APPROVE, REJECT])
    _add_common(start)

    resume = sub.add_parser("resume", help="retoma uma execução pausada")
    resume.add_argument("--workdir", required=True)
    resume.add_argument("--thread-id", required=True)
    resume.add_argument("--decision", required=True, choices=[APPROVE, REJECT])
    resume.add_argument("--reviewer", required=True)
    resume.add_argument("--comment", default="")
    _add_common(resume)

    run = sub.add_parser("run", help="roda os cenários G0, G1 e G2")
    run.add_argument("--dataset", default="titanic")
    run.add_argument("--seed", type=int, default=42)
    run.add_argument("--input", help="CSV bruto (padrão: datasets/raw/<dataset>.csv)")
    run.add_argument("--target")
    run.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    _add_common(run)

    args = parser.parse_args(argv)
    if args.command == "start":
        report = start_run(
            args.input, args.workdir, thread_id=args.thread_id,
            human_decision=args.human_decision,
            plan_path=args.plan, servers_path=args.servers,
            team_path=args.team, protected_columns=args.protected,
        )
        print(json.dumps({"status": report["status"], "pid": report["pid"]}))
    elif args.command == "resume":
        report = resume_run(
            args.workdir, thread_id=args.thread_id, decision=args.decision,
            reviewer=args.reviewer, comment=args.comment,
            plan_path=args.plan, servers_path=args.servers, team_path=args.team,
        )
        print(json.dumps({"status": report["status"], "pid": report["pid"]}))
    else:
        target = args.target or DATASETS.get(args.dataset, {}).get("target")
        if not target:
            parser.error("--target é obrigatório para datasets desconhecidos")
        raw = args.input or str(REPO_ROOT / "datasets" / "raw" / f"{args.dataset}.csv")
        result = run_experiment(
            raw, dataset=args.dataset, seed=args.seed, target=target,
            output_dir=args.output_dir, plan_path=args.plan, servers_path=args.servers,
            team_path=args.team,
        )
        print(json.dumps(
            {s["scenario"]: s["final_status"] for s in result["scenarios"]},
            ensure_ascii=False,
        ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
