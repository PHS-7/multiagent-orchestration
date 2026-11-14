"""Pausa HITL real, checkpoint durável em SQLite e retomada do orquestrador."""

import asyncio
from pathlib import Path

import pandas as pd

from src.experiments.governance import run_experiment
from src.orchestrator.checkpoints import SqliteCheckpointSaver
from src.orchestrator.graph import run_orchestrator
from src.orchestrator.plan import load_plan
from src.orchestrator.registry import connect_clients, load_server_configs

REPO_ROOT = Path(__file__).resolve().parents[2]
SERVERS_PATH = REPO_ROOT / "configs" / "mcp_servers.json"
PLAN_PATH = REPO_ROOT / "configs" / "pipelines" / "default.json"
BEFORE_REVIEW = [
    "validate_plan",
    "profile_dataset",
    "remove_duplicates",
    "impute_missing_values",
    "validate_missing_values",
]


def _write_sample(workdir: Path) -> Path:
    csv = workdir / "in.csv"
    pd.DataFrame(
        {"age": [20.0, 20.0, None, 40.0], "city": ["sp", "sp", "rj", "mg"]}
    ).to_csv(csv, index=False)
    return csv


async def _phase(workdir: Path, *, csv: Path | None = None, resume=None):
    """Uma fase com conexões MCP e checkpointer próprios (como um processo novo)."""
    configs = load_server_configs(SERVERS_PATH, cwd=REPO_ROOT)
    saver = SqliteCheckpointSaver(workdir / "checkpoints.sqlite")
    async with connect_clients(configs) as clients:
        return await run_orchestrator(
            clients, str(csv or ""), str(workdir / "out"), plan=load_plan(PLAN_PATH),
            human_decision="pending", thread_id="hitl",
            checkpointer=saver, resume=resume,
        )


def _pause_then(tmp_path: Path, answer):
    csv = _write_sample(tmp_path)
    paused = asyncio.run(_phase(tmp_path, csv=csv))
    mtimes = {p.name: p.stat().st_mtime_ns for p in (tmp_path / "out").glob("*.csv")}
    resumed = asyncio.run(_phase(tmp_path, resume=answer))
    return paused, resumed, mtimes


def test_pending_decision_pauses_at_human_review(tmp_path):
    paused = asyncio.run(_phase(tmp_path, csv=_write_sample(tmp_path)))
    assert paused["status"] == "awaiting_human_review"
    assert paused["operations"] == BEFORE_REVIEW
    assert paused["interrupts"][0]["step"] == "human_review"
    assert paused["final_dataset_path"] is None
    # nada posterior à revisão foi produzido
    assert sorted(p.name for p in (tmp_path / "out").glob("*.csv")) == [
        "01_deduplicated.csv",
        "02_imputed.csv",
    ]
    assert SqliteCheckpointSaver(tmp_path / "checkpoints.sqlite").count("hitl") > 0


def test_resume_with_approval_completes_without_reexecution(tmp_path):
    answer = {"decision": "approve", "reviewer": "ana", "comment": "ok"}
    paused, resumed, mtimes = _pause_then(tmp_path, answer)
    assert resumed["status"] == "completed"
    assert resumed["operations"][: len(BEFORE_REVIEW)] == paused["operations"]
    assert resumed["operations"][len(BEFORE_REVIEW):] == [
        "human_review",
        "normalize_numeric_columns",
        "encode_categorical_columns",
        "finalize",
    ]
    # artefatos anteriores à pausa não foram regravados
    for name, mtime in mtimes.items():
        assert (tmp_path / "out" / name).stat().st_mtime_ns == mtime
    review = resumed["human_reviews"][0]
    assert review["decision"] == "approve"
    assert review["reviewer"] == "ana"
    assert review["mode"] == "interrupt"
    assert review["timestamp"]
    assert Path(resumed["final_dataset_path"]).name == "04_encoded.csv"


def test_resume_with_rejection_stops_flow(tmp_path):
    _, resumed, _ = _pause_then(tmp_path, {"decision": "reject", "reviewer": "ana"})
    assert resumed["status"] == "rejected_by_human"
    assert "normalize_numeric_columns" not in resumed["operations"]
    assert not (tmp_path / "out" / "03_normalized.csv").exists()
    assert resumed["human_reviews"][0]["decision"] == "reject"


def test_unrecognized_answer_is_never_treated_as_approval(tmp_path):
    _, resumed, _ = _pause_then(tmp_path, {"decision": "talvez", "reviewer": "ana"})
    assert resumed["status"] == "rejected_by_human"
    assert resumed["human_reviews"][0]["unrecognized_decision"] == "talvez"


def test_checkpoints_survive_a_new_saver_instance(tmp_path):
    asyncio.run(_phase(tmp_path, csv=_write_sample(tmp_path)))
    first = SqliteCheckpointSaver(tmp_path / "checkpoints.sqlite")
    second = SqliteCheckpointSaver(tmp_path / "checkpoints.sqlite")
    assert first.count("hitl") == second.count("hitl") > 0
    second.delete_thread("hitl")
    assert SqliteCheckpointSaver(tmp_path / "checkpoints.sqlite").count("hitl") == 0


def test_governance_experiment_across_processes(tmp_path):
    raw = tmp_path / "raw.csv"
    pd.DataFrame(
        {
            "age": [20.0, 31.0, 45.0, 52.0, 18.0, 63.0, 27.0, 39.0] * 5,
            "city": ["sp", "rj", "mg", "sp", "rj", "mg", "sp", "ba"] * 5,
            "y": [0, 1, 0, 1, 0, 1, 1, 0] * 5,
        }
    ).to_csv(raw, index=False)
    result = run_experiment(
        raw, dataset="amostra", seed=7, target="y", output_dir=tmp_path / "gov"
    )
    scenarios = {s["scenario"]: s for s in result["scenarios"]}
    approved = scenarios["G1_pausa_aprovacao"]
    assert approved["paused"] and approved["process_restarted"]
    assert approved["operations_reexecuted"] == 0
    assert approved["artifacts_before_pause_preserved"]
    assert approved["output_equals_reference"]
    assert approved["review_logged"]
    rejected = scenarios["G2_pausa_rejeicao"]
    assert rejected["final_status"] == "rejected_by_human"
    assert rejected["output_equals_reference"] is False
    assert result["baseline"]["supports_pause"] is False
    assert (tmp_path / "gov" / "governance.csv").is_file()
