"""Especificação de agentes e política de decisão por regras (sem MCP)."""

import json

import pytest

from src.orchestrator.registry import ToolBinding, ToolRegistry
from src.orchestrator.team import (
    RulePolicy,
    TeamError,
    agent_from_dict,
    evaluate_expectation,
    load_team,
    select_columns,
    validate_team,
)

AGENT = {
    "name": "limpeza",
    "role": "teste",
    "servers": ["srv"],
    "observe": {"tool": "perfil"},
    "rules": [
        {
            "id": "dedup",
            "when": [{"metric": "details.n_duplicates", "op": ">", "value": 0}],
            "action": {"tool": "dedup"},
            "rationale": "há duplicatas",
        },
        {
            "id": "mediana",
            "select": {
                "from": "details.column_profile",
                "where": [
                    {"field": "kind", "op": "==", "value": "numeric"},
                    {"field": "missing", "op": ">", "value": 0},
                    {"field": "abs_skewness", "op": ">", "value": 1.0},
                ],
                "exclude": "$context.protected_columns",
            },
            "action": {"tool": "imputar", "args": {"strategy": "median", "columns": "$selected"}},
        },
        {
            "id": "media",
            "select": {
                "from": "details.column_profile",
                "where": [
                    {"field": "kind", "op": "==", "value": "numeric"},
                    {"field": "missing", "op": ">", "value": 0},
                ],
            },
            "action": {"tool": "imputar", "args": {"strategy": "mean", "columns": "$selected"}},
        },
    ],
    "goal": {"tool": "validar", "expect": {"field": "status", "op": "==", "value": "success"}},
}


def _observation(duplicates=0, **columns):
    return {"details": {"n_duplicates": duplicates, "column_profile": columns}}


def _numeric(missing=0, skew=0.0):
    return {"kind": "numeric", "missing": missing, "abs_skewness": skew}


def _spec():
    return agent_from_dict(AGENT).to_state()


def test_first_applicable_rule_wins():
    obs = _observation(3, a=_numeric(2, 2.5))
    decision = RulePolicy().decide(_spec(), obs, [], {})
    assert decision["rule"] == "dedup"
    assert decision["rationale"] == "há duplicatas"


def test_decision_depends_on_column_profile():
    obs = _observation(0, torta=_numeric(4, 2.5), simetrica=_numeric(1, 0.2), cheia=_numeric(0))
    first = RulePolicy().decide(_spec(), obs, [], {})
    assert (first["rule"], first["selected"]) == ("mediana", ["torta"])
    assert first["args"] == {"strategy": "median", "columns": ["torta"]}
    second = RulePolicy().decide(_spec(), obs, ["mediana"], {})
    assert second["rule"] == "media"
    assert set(second["selected"]) == {"torta", "simetrica"}


def test_fired_rules_are_not_repeated_and_none_ends_the_cycle():
    obs = _observation(3)
    assert RulePolicy().decide(_spec(), obs, ["dedup"], {}) is None
    assert RulePolicy().decide(_spec(), _observation(0, a=_numeric(0)), [], {}) is None


def test_protected_columns_come_from_context():
    obs = _observation(0, alvo=_numeric(2, 3.0), x=_numeric(2, 3.0))
    decision = RulePolicy().decide(_spec(), obs, [], {"protected_columns": ["alvo"]})
    assert decision["selected"] == ["x"]


def test_undefined_measure_never_satisfies_a_condition():
    obs = _observation(0, constante={"kind": "numeric", "missing": 1, "abs_skewness": None})
    select = AGENT["rules"][1]["select"]
    assert select_columns(obs, select, {}) == []


def test_goal_expectation():
    expect = AGENT["goal"]["expect"]
    assert evaluate_expectation({"status": "success"}, expect, {})
    assert not evaluate_expectation({"status": "failed"}, expect, {})


@pytest.mark.parametrize(
    "mutation",
    [
        lambda a: a.pop("servers"),
        lambda a: a.pop("observe"),
        lambda a: a.update(rules=[]),
        lambda a: a["rules"][0].pop("id"),
        lambda a: a["rules"][0]["when"][0].update(op="~"),
        lambda a: a["rules"].append(dict(a["rules"][0])),
        lambda a: a["rules"][0].update(when=[], select=None),
    ],
)
def test_malformed_agent_is_rejected(mutation):
    raw = json.loads(json.dumps(AGENT))
    mutation(raw)
    with pytest.raises(TeamError):
        agent_from_dict(raw)


def _registry(*tools, server="srv"):
    schema = {"properties": {"input_path": {}, "strategy": {}, "columns": {}}}
    return ToolRegistry(
        [ToolBinding(server=server, name=t, description=None, input_schema=schema) for t in tools]
    )


def _team(tmp_path, agent=AGENT):
    (tmp_path / "agente.json").write_text(json.dumps(agent), encoding="utf-8")
    (tmp_path / "equipe.json").write_text(
        json.dumps({"members": [{"agent": "agente.json"}, {"type": "human_review"}]}),
        encoding="utf-8",
    )
    return load_team(tmp_path / "equipe.json")


def test_team_is_validated_against_discovered_tools(tmp_path):
    team = _team(tmp_path)
    assert validate_team(team, _registry("perfil", "dedup", "imputar", "validar")) == []
    errors = validate_team(team, _registry("perfil", "dedup", "validar"))
    assert len(errors) == 2 and all("imputar" in error for error in errors)


def test_agent_cannot_use_tools_outside_its_servers(tmp_path):
    team = _team(tmp_path)
    errors = validate_team(team, _registry("perfil", "dedup", "imputar", "validar", server="outro"))
    assert errors and all("permitidos" in error for error in errors)


def test_unknown_and_injected_arguments_are_reported(tmp_path):
    agent = json.loads(json.dumps(AGENT))
    agent["rules"][1]["action"]["args"]["inexistente"] = 1
    agent["rules"][2]["action"]["args"]["input_path"] = "x.csv"
    registry = _registry("perfil", "dedup", "imputar", "validar")
    errors = validate_team(_team(tmp_path, agent), registry)
    assert any("inexistente" in error for error in errors)
    assert any("preenchidos pelo orquestrador" in error for error in errors)


def test_team_requires_agents_and_unique_names(tmp_path):
    (tmp_path / "e.json").write_text(json.dumps({"members": [{"type": "human_review"}]}))
    with pytest.raises(TeamError):
        load_team(tmp_path / "e.json")
    (tmp_path / "agente.json").write_text(json.dumps(AGENT), encoding="utf-8")
    (tmp_path / "d.json").write_text(
        json.dumps({"members": [{"agent": "agente.json"}, {"agent": "agente.json"}]})
    )
    with pytest.raises(TeamError):
        load_team(tmp_path / "d.json")
