"""Equipes do experimento de reativação (falha induzida por configuração)."""

import asyncio
import hashlib
from pathlib import Path

import pandas as pd
import pytest

from src.experiments.reactivation import TEAMS, summarize_state
from src.orchestrator.registry import connect_clients, load_server_configs
from src.orchestrator.supervisor import run_team
from src.orchestrator.team import load_team

REPO_ROOT = Path(__file__).resolve().parents[2]
SERVERS_PATH = REPO_ROOT / "configs" / "mcp_servers.json"


def _dirty_df() -> pd.DataFrame:
    rows = 40
    df = pd.DataFrame(
        {
            "idade": [20.0 + (i % 30) for i in range(rows)],
            "renda": [1000.0 + 10 * i for i in range(rows)],
            "cidade": [["sp", "rj", "mg"][i % 3] for i in range(rows)],
            "alvo": [i % 2 for i in range(rows)],
        }
    )
    df.loc[[3, 7], "idade"] = None
    df.loc[[4], "cidade"] = None
    return df


async def _run(workdir: Path, csv: Path, label: str):
    configs = load_server_configs(SERVERS_PATH, cwd=REPO_ROOT)
    async with connect_clients(configs) as clients:
        return await run_team(
            clients, str(csv), str(workdir / label), team=load_team(TEAMS[label]),
            context={"protected_columns": ["alvo"]}, thread_id=label,
        )


@pytest.fixture(scope="module")
def states(tmp_path_factory):
    workdir = tmp_path_factory.mktemp("reativacao")
    csv = workdir / "in.csv"
    _dirty_df().to_csv(csv, index=False)
    return {label: asyncio.run(_run(workdir, csv, label)) for label in TEAMS}


def _sha(path: str) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def test_default_team_reaches_goal_on_first_activation(states):
    summary = summarize_state(states["padrao"])
    assert summary["status"] == "completed"
    assert summary["first_agent_activations"] == 1 and summary["goal_checks_failed"] == 0


def test_supervisor_reactivates_agent_until_goal_is_met(states):
    state = states["reativacao"]
    summary = summarize_state(state)
    assert summary["status"] == "completed"
    assert [(h["to"], h["attempt"]) for h in state["handoffs"]] == [
        ("data_cleaner", 1), ("data_cleaner", 2), ("feature_engineer", 1)]
    assert summary["goal_checks_failed"] == 1
    assert summary["decisions_attempt2"] >= 1 and summary["next_agent_activated"]
    assert _sha(state["final_dataset_path"]) == _sha(states["padrao"]["final_dataset_path"])


def test_supervisor_stops_when_attempts_are_exhausted(states):
    state = states["esgotamento"]
    summary = summarize_state(state)
    assert summary["status"] == "failed" and state["final_dataset_path"] is None
    assert summary["first_agent_activations"] == 2 and summary["goal_checks_failed"] == 2
    assert not summary["next_agent_activated"]
    assert "objetivo não atingido" in summary["errors"]
