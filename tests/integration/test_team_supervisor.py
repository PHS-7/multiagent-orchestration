"""Supervisor coordenando agentes reais sobre servidores MCP."""

import asyncio
import json
from pathlib import Path

import pandas as pd
import pytest

from src.orchestrator.checkpoints import SqliteCheckpointSaver
from src.orchestrator.registry import connect_clients, load_server_configs
from src.orchestrator.supervisor import run_team
from src.orchestrator.team import load_team

REPO_ROOT = Path(__file__).resolve().parents[2]
SERVERS_PATH = REPO_ROOT / "configs" / "mcp_servers.json"
TEAM_PATH = REPO_ROOT / "configs" / "teams" / "default.json"
AGENTS_DIR = REPO_ROOT / "configs" / "agents"


def _dirty_df() -> pd.DataFrame:
    rows = 40
    df = pd.DataFrame(
        {
            "idade": [20.0 + (i % 30) for i in range(rows)],
            "renda": [1000.0 + 10 * i for i in range(rows)],
            "cidade": [["sp", "rj", "mg"][i % 3] for i in range(rows)],
            "codigo": [f"id-{i}" for i in range(rows)],
            "alvo": [i % 2 for i in range(rows)],
        }
    )
    df.loc[0, "renda"] = 900000.0  # cauda longa -> coluna assimétrica
    df.loc[[3, 7], "idade"] = None
    df.loc[[5, 9], "renda"] = None
    df.loc[[4], "cidade"] = None
    return pd.concat([df, df.iloc[[1, 2]]], ignore_index=True)  # 2 duplicatas


def _write(workdir: Path, df: pd.DataFrame) -> Path:
    csv = workdir / "in.csv"
    df.to_csv(csv, index=False)
    return csv


async def _run(workdir: Path, csv: Path | None, *, team=None, decision="approve",
               saver=None, resume=None):
    configs = load_server_configs(SERVERS_PATH, cwd=REPO_ROOT)
    async with connect_clients(configs) as clients:
        return await run_team(
            clients, str(csv or ""), str(workdir / "out"), team=team or load_team(TEAM_PATH),
            context={"protected_columns": ["alvo"]}, human_decision=decision,
            thread_id="equipe", checkpointer=saver, resume=resume,
        )


@pytest.fixture(scope="module")
def completed(tmp_path_factory):
    workdir = tmp_path_factory.mktemp("equipe")
    csv = _write(workdir, _dirty_df())
    return {"state": asyncio.run(_run(workdir, csv)), "input": csv}


def _decisions(state):
    return {d["rule"]: d for d in state["decisions"]}


def test_team_completes_and_agents_take_turns(completed):
    state = completed["state"]
    assert state["status"] == "completed" and state["errors"] == []
    assert [h["to"] for h in state["handoffs"]] == ["data_cleaner", "feature_engineer"]
    agents = [d["agent"] for d in state["decisions"]]
    assert agents == sorted(agents, key=["data_cleaner", "feature_engineer"].index)


def test_cleaner_chooses_strategy_per_column(completed):
    decisions = _decisions(completed["state"])
    assert decisions["imputar_mediana"]["selected"] == ["renda"]
    assert decisions["imputar_mediana"]["args"]["strategy"] == "median"
    assert decisions["imputar_media"]["selected"] == ["idade"]
    assert decisions["imputar_moda"]["selected"] == ["cidade"]
    assert "imputar_constante" not in decisions


def test_feature_engineer_protects_target_and_skips_identifiers(completed):
    decisions = _decisions(completed["state"])
    assert decisions["normalizar_zscore"]["selected"] == ["renda"]
    assert decisions["normalizar_minmax"]["selected"] == ["idade"]
    assert decisions["codificar_baixa_cardinalidade"]["selected"] == ["cidade"]
    final = pd.read_csv(completed["state"]["final_dataset_path"])
    assert set(final["alvo"]) == {0, 1}
    assert "codigo" in final.columns and "cidade" not in final.columns
    assert len(final) == 40 and int(final.isna().sum().sum()) == 0


def test_every_decision_is_recorded_with_rationale(completed):
    for decision in completed["state"]["decisions"]:
        assert decision["rationale"] and decision["timestamp"]
        assert decision["iteration"] >= 1 and decision["attempt"] == 1


def test_input_is_not_overwritten(completed):
    pd.testing.assert_frame_equal(pd.read_csv(completed["input"]), _dirty_df())


def test_agents_adapt_to_a_clean_dataset(tmp_path):
    clean = _dirty_df().iloc[:40].copy()
    clean["idade"] = clean["idade"].fillna(30.0)
    clean["renda"] = clean["renda"].fillna(1500.0)
    clean["cidade"] = clean["cidade"].fillna("sp")
    state = asyncio.run(_run(tmp_path, _write(tmp_path, clean)))
    assert state["status"] == "completed"
    assert {d["agent"] for d in state["decisions"]} == {"feature_engineer"}


def test_rejection_at_handoff_stops_before_next_agent(tmp_path):
    state = asyncio.run(_run(tmp_path, _write(tmp_path, _dirty_df()), decision="reject"))
    assert state["status"] == "rejected_by_human"
    assert [h["to"] for h in state["handoffs"]] == ["data_cleaner"]
    assert {d["agent"] for d in state["decisions"]} == {"data_cleaner"}


def test_pause_at_handoff_and_resume_from_checkpoint(tmp_path):
    csv = _write(tmp_path, _dirty_df())
    db = tmp_path / "checkpoints.sqlite"
    paused = asyncio.run(_run(tmp_path, csv, decision="pending", saver=SqliteCheckpointSaver(db)))
    assert paused["status"] == "awaiting_human_review"
    shown = paused["interrupts"][0]
    assert {d["agent"] for d in shown["decisions_so_far"]} == {"data_cleaner"}
    before = {p.name: p.stat().st_mtime_ns for p in (tmp_path / "out").glob("*.csv")}

    resumed = asyncio.run(
        _run(tmp_path, None, decision="pending", saver=SqliteCheckpointSaver(db),
             resume={"decision": "approve", "reviewer": "ana"})
    )
    assert resumed["status"] == "completed"
    assert resumed["operations"][: len(paused["operations"])] == paused["operations"]
    for name, mtime in before.items():
        assert (tmp_path / "out" / name).stat().st_mtime_ns == mtime
    assert resumed["human_reviews"][0]["reviewer"] == "ana"


def _team_file(tmp_path: Path, mutate) -> Path:
    cleaner = json.loads((AGENTS_DIR / "data_cleaner.json").read_text(encoding="utf-8"))
    mutate(cleaner)
    (tmp_path / "limpeza.json").write_text(json.dumps(cleaner), encoding="utf-8")
    path = tmp_path / "equipe.json"
    path.write_text(
        json.dumps({"max_attempts": 2, "members": [{"agent": "limpeza.json"}]}), encoding="utf-8"
    )
    return path


def test_supervisor_reactivates_agent_then_fails_when_goal_is_not_reached(tmp_path):
    # Agente sem regras de imputação: o objetivo (sem ausentes) nunca é atingido.
    team = load_team(_team_file(tmp_path, lambda a: a.update(rules=a["rules"][:1])))
    state = asyncio.run(_run(tmp_path, _write(tmp_path, _dirty_df()), team=team))
    assert state["status"] == "failed"
    assert [h["attempt"] for h in state["handoffs"]] == [1, 2]
    assert "objetivo não atingido após 2 tentativa(s)" in state["errors"][0]


def test_invalid_team_fails_before_any_tool_runs(tmp_path):
    def break_rule(agent):
        agent["rules"][0]["action"]["tool"] = "ferramenta_inexistente"

    team = load_team(_team_file(tmp_path, break_rule))
    state = asyncio.run(_run(tmp_path, _write(tmp_path, _dirty_df()), team=team))
    assert state["status"] == "failed"
    assert state["operations"] == ["validate_team", "finalize"]
    assert not list((tmp_path / "out").glob("*.csv"))
