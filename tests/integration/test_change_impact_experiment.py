"""Executa o experimento de impacto de mudança completo (patches reais).

Além de testar o harness, fixa os resultados das tarefas como regressão: se
uma alteração futura no código fizer um change-set deixar de aplicar, de
surtir efeito ou de ser equivalente entre cenários, este teste falha.
"""

import pytest

from src.experiments.change_impact import run_change_impact


@pytest.fixture(scope="module")
def report():
    return run_change_impact(output_dir=None)


def _rows(report, scenario):
    return [row for row in report["rows"] if row["scenario"] == scenario]


def test_original_scenarios_are_equivalent(report):
    assert report["original_outputs_equivalent"] is True


def test_every_change_set_applies_runs_and_takes_effect(report):
    assert len(report["rows"]) == 9  # 3 tarefas x (baseline, mcp, agents)
    for row in report["rows"]:
        assert row["run_status"] in {"success", "completed"}, row["errors"]
        assert row["effect_observed"], row["task"]
        assert row["expected_operation_found"], row["task"]


def test_fixed_step_change_sets_are_equivalent_across_scenarios(report):
    for scenario in ("baseline", "mcp"):
        assert all(row["equivalent_across_scenarios"] for row in _rows(report, scenario))
    # A equipe decide por coluna: não há equivalência byte a byte a exigir.
    assert all(row["equivalent_across_scenarios"] is None for row in _rows(report, "agents"))


def test_mcp_changes_never_touch_the_orchestrator(report):
    for row in _rows(report, "mcp"):
        assert row["delta_loc_orchestrator"] == 0, row["task"]
        assert row["requires_orchestrator_redeploy"] is False
        assert row["tool_refs_orchestrator_after"] == 0


def test_agent_team_changes_never_touch_the_orchestrator(report):
    rows = _rows(report, "agents")
    assert len(rows) == 3
    for row in rows:
        assert row["delta_loc_orchestrator"] == 0, row["task"]
        assert row["requires_orchestrator_redeploy"] is False
        assert row["tool_refs_orchestrator_after"] == 0
        assert row["delta_loc_config"] > 0, row["task"]


def test_baseline_changes_require_orchestrator_edits(report):
    for row in _rows(report, "baseline"):
        assert row["delta_loc_orchestrator"] > 0, row["task"]
        assert row["requires_orchestrator_redeploy"] is True
