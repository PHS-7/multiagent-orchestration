from src.orchestrator.state import (
    APPROVE,
    REJECT,
    STATUS_RUNNING,
    initial_state,
)


def test_initial_state_defaults():
    state = initial_state("in.csv", "out")

    assert state["input_path"] == "in.csv"
    assert state["output_dir"] == "out"
    assert state["current_dataset_path"] == "in.csv"  # começa apontando p/ o input
    assert state["final_dataset_path"] is None
    assert state["operations"] == []
    assert state["reports"] == []
    assert state["errors"] == []
    assert state["status"] == STATUS_RUNNING
    assert state["human_decision"] == APPROVE
    assert state["human_approval_required"] is True


def test_initial_state_accepts_reject_decision():
    state = initial_state("in.csv", "out", human_decision=REJECT)
    assert state["human_decision"] == REJECT
